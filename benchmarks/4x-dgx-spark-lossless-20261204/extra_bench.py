#!/usr/bin/env python3
"""Extra benchmarks covering C4 concurrent decode and 4-way cold & warm burst prefill."""
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
OUT = sys.argv[2]
MODEL = "deepseek-v4.1-flash"

C4_PROMPTS = [
    "Write a thorough Python LRU cache with TTL expiration, thread safety, type hints, and unit tests.",
    "Write a Rust CSV parser handling quoted fields, escaped quotes, and streaming iteration with tests.",
    "Explain how TCP congestion control (CUBIC and BBR) works in detail, comparing queue buildup and fairness.",
    "Write a C++20 lock-free SPSC ring buffer with acquire/release memory ordering proofs and tests.",
]

def stream_req(messages, max_tokens=512, thinking=True, effort="high", temperature=0.0):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking, "reasoning_effort": effort},
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                if (d.get("reasoning_content") or d.get("content")) and t_first is None:
                    t_first = time.perf_counter()
    t_end = time.perf_counter()
    ctok = int(usage.get("completion_tokens") or 0)
    ptok = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    dec_s = (t_end - t_first) if t_first else 0.0
    return {
        "ptok": ptok,
        "cached": cached,
        "ctok": ctok,
        "ttft_s": round(ttft, 3),
        "wall_s": round(t_end - t0, 3),
        "dec_tps": round((ctok - 1) / dec_s, 2) if dec_s > 0 and ctok > 1 else 0.0,
    }

def main():
    nonce = int(time.time()) % 100000
    res = {"url": URL, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. C4 Thinking ON (512 tok each, T=0)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_req, [{"role": "user", "content": f"[c4-{nonce}-{i}] " + C4_PROMPTS[i]}], 512, True, "high", 0.0)
            for i in range(4)
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot = sum(o["ctok"] for o in outs)
    res["c4_high_t0"] = {
        "wall_s": round(wall, 3),
        "total_tokens": tot,
        "agg_tps": round(tot / wall, 2),
        "per_stream_dec_tps": [o["dec_tps"] for o in outs],
        "ttft_s": [o["ttft_s"] for o in outs],
    }
    print(f"c4_high_t0        agg={res['c4_high_t0']['agg_tps']:6.2f} tok/s  per={res['c4_high_t0']['per_stream_dec_tps']}  ttft={res['c4_high_t0']['ttft_s']}", flush=True)

    # 2. C4 Thinking OFF (512 tok each, T=0)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_req, [{"role": "user", "content": f"[c4off-{nonce}-{i}] " + C4_PROMPTS[i]}], 512, False, "high", 0.0)
            for i in range(4)
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot = sum(o["ctok"] for o in outs)
    res["c4_nothink_t0"] = {
        "wall_s": round(wall, 3),
        "total_tokens": tot,
        "agg_tps": round(tot / wall, 2),
        "per_stream_dec_tps": [o["dec_tps"] for o in outs],
        "ttft_s": [o["ttft_s"] for o in outs],
    }
    print(f"c4_nothink_t0     agg={res['c4_nothink_t0']['agg_tps']:6.2f} tok/s  per={res['c4_nothink_t0']['per_stream_dec_tps']}  ttft={res['c4_nothink_t0']['ttft_s']}", flush=True)

    # 3. 4-way cold burst prefill (~700 tok each, max_tokens=16)
    filler = " ".join(f"word{k}" for k in range(320))
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_req, [{"role": "user", "content": f"[burst-{nonce}-{i}] {filler}\nSummarize in one sentence."}], 16, False, "high", 0.0)
            for i in range(4)
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    res["burst4_cold"] = {
        "wall_s": round(wall, 3),
        "ptoks": [o["ptok"] for o in outs],
        "ttft_s": [o["ttft_s"] for o in outs],
        "max_ttft_s": max(o["ttft_s"] for o in outs),
    }
    print(f"burst4_cold       max_ttft={res['burst4_cold']['max_ttft_s']:.3f}s  ttfts={res['burst4_cold']['ttft_s']}  ptoks={res['burst4_cold']['ptoks']}", flush=True)

    # 4. 4-way warm shared-prefix burst (6K shared system prompt + ~500 new tok each)
    shared_sys = f"[shared-{nonce}] " + " ".join(f"entry_{k}_subsystem_alpha_status_ok" for k in range(850))
    # Seed the shared prefix once
    stream_req([{"role": "system", "content": shared_sys}, {"role": "user", "content": "Acknowledge."}], 8, False, "high", 0.0)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_req, [{"role": "system", "content": shared_sys}, {"role": "user", "content": f"Task {i}: {filler}\nAnswer OK."}], 16, False, "high", 0.0)
            for i in range(4)
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    res["burst4_warm"] = {
        "wall_s": round(wall, 3),
        "ptoks": [o["ptok"] for o in outs],
        "cached": [o["cached"] for o in outs],
        "ttft_s": [o["ttft_s"] for o in outs],
        "max_ttft_s": max(o["ttft_s"] for o in outs),
    }
    print(f"burst4_warm       max_ttft={res['burst4_warm']['max_ttft_s']:.3f}s  ttfts={res['burst4_warm']['ttft_s']}  cached={res['burst4_warm']['cached']}", flush=True)

    json.dump(res, open(OUT, "w"), indent=2)
    print(f"Saved -> {OUT}")

if __name__ == "__main__":
    main()
