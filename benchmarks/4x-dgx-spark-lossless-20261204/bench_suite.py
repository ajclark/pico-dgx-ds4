#!/usr/bin/env python3
"""Apples-to-apples streaming HTTP benchmark suite for TensorFold vs pico-dgx-ds4.
Covers:
  - C1 prose / code / code_edit with thinking=True, effort=high (75) and effort=max (100), T=0
  - C1 prose / code with thinking=True, effort=high (75), sampled (T=1.0, top_p=0.95)
  - C1 file-rewrite (exercises copy-speculation) with thinking=True, effort=high, T=0
  - C2 concurrent (2 simultaneous thinking=True, effort=high, T=0 streams)
  - Cold prefill (~16K tokens) + Turn-2 conversation resumption (warm TTFT + cached_tokens)
Usage: bench_suite.py URL OUT.json
"""
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
OUT = sys.argv[2]
MODEL = "deepseek-v4.1-flash"

PROSE_PROMPT = (
    "Write a thorough, well-structured technical essay explaining how modern out-of-order "
    "superscalar CPUs use reorder buffers, register renaming, branch predictors, and speculative "
    "memory disambiguation to extract instruction-level parallelism, and why Spectre-class "
    "microarchitectural side channels arise from those exact mechanisms. Include concrete examples."
)

CODE_PROMPT = (
    "Implement a complete, self-contained Python 3 module for a persistent, crash-safe write-ahead "
    "log (WAL) backed key-value store supporting put, delete, get, range scan, CRC32 record framing, "
    "log compaction with atomic rename, and recovery from truncated tail records. Include comprehensive "
    "type annotations, docstrings, and an inline self-test suite."
)

CODE_FILE = '''"""Simple in-memory HTTP rate limiter with token bucket and sliding window."""
from __future__ import annotations
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class BucketState:
    tokens: float
    last_refill: float
    capacity: float
    refill_rate: float


class TokenBucketLimiter:
    """Thread-safe per-key token bucket rate limiter."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        if capacity <= 0 or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        self._capacity = float(capacity)
        self._refill_rate = float(refill_rate)
        self._lock = threading.Lock()
        self._buckets: Dict[str, BucketState] = {}

    def allow(self, key: str, cost: float = 1.0, now: Optional[float] = None) -> Tuple[bool, float]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                b = BucketState(self._capacity, ts, self._capacity, self._refill_rate)
                self._buckets[key] = b
            elapsed = max(0.0, ts - b.last_refill)
            b.tokens = min(b.capacity, b.tokens + elapsed * b.refill_rate)
            b.last_refill = ts
            if b.tokens >= cost:
                b.tokens -= cost
                return True, 0.0
            wait_s = (cost - b.tokens) / b.refill_rate
            return False, wait_s

    def reset(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)

    def keys(self) -> int:
        with self._lock:
            return len(self._buckets)
'''

CODE_EDIT_PROMPT = (
    "Here is a Python module:\n\n```python\n" + CODE_FILE + "\n```\n\n"
    "Refactor this module in full (emit the complete updated file, keeping all existing methods "
    "and docstrings intact) to add: (1) an optional max_keys LRU eviction cap so idle keys cannot "
    "grow memory unboundedly, (2) a `stats()` method returning hits/misses/evictions, and "
    "(3) per-key custom rate overrides via `set_limit(key, capacity, refill_rate)`."
)


def stream_chat(messages, max_tokens, thinking=True, effort="high", temperature=0.0, top_p=1.0, seed=None):
    ctk = {"enable_thinking": thinking}
    if effort is not None:
        ctk["reasoning_effort"] = effort
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": ctk,
    }
    if seed is not None:
        body["seed"] = seed
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    reasoning_parts = []
    content_parts = []
    usage = {}
    finish_reason = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            if rc:
                if t_first is None:
                    t_first = time.perf_counter()
                reasoning_parts.append(rc)
                chunks += 1
            if ct:
                if t_first is None:
                    t_first = time.perf_counter()
                content_parts.append(ct)
                chunks += 1
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (t_first - t0) if t_first is not None else wall_s
    dec_s = (t_end - t_first) if t_first is not None else 0.0
    comp_toks = usage.get("completion_tokens") or chunks
    prompt_toks = usage.get("prompt_tokens") or 0
    cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_tps = ((comp_toks - 1) / dec_s) if (dec_s > 0 and comp_toks > 1) else 0.0
    wall_tps = (comp_toks / wall_s) if wall_s > 0 else 0.0
    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    sha = hashlib.sha256((reasoning + "\n<<<SEP>>>\n" + content).encode()).hexdigest()[:12]
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "dec_s": round(dec_s, 3),
        "wall_s": round(wall_s, 3),
        "dec_tps": round(dec_tps, 2),
        "wall_tps": round(wall_tps, 2),
        "finish_reason": finish_reason,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "sha": sha,
    }


def main():
    results = {"url": URL, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cases": {}}

    # Warmup
    print("Warmup...", flush=True)
    stream_chat([{"role": "user", "content": "Say OK."}], max_tokens=16, thinking=False, effort=None, temperature=0.0)

    # 1. C1 thinking=True, effort=high, T=0 (prose 600, code 800, code_edit 700)
    c1_cases = [
        ("c1_high_t0_prose", [{"role": "user", "content": PROSE_PROMPT}], 600, True, "high", 0.0, 1.0, None),
        ("c1_high_t0_code", [{"role": "user", "content": CODE_PROMPT}], 800, True, "high", 0.0, 1.0, None),
        ("c1_high_t0_code_edit", [{"role": "user", "content": CODE_EDIT_PROMPT}], 700, True, "high", 0.0, 1.0, None),
        # 2. C1 thinking=True, effort=max (100), T=0
        ("c1_max_t0_prose", [{"role": "user", "content": PROSE_PROMPT}], 600, True, "max", 0.0, 1.0, None),
        ("c1_max_t0_code", [{"role": "user", "content": CODE_PROMPT}], 800, True, "max", 0.0, 1.0, None),
        # 3. C1 thinking=True, effort=high, sampled (T=1.0, top_p=0.95)
        ("c1_high_samp_prose", [{"role": "user", "content": PROSE_PROMPT}], 600, True, "high", 1.0, 0.95, 42),
        ("c1_high_samp_code", [{"role": "user", "content": CODE_PROMPT}], 800, True, "high", 1.0, 0.95, 42),
        # 4. C1 thinking=False, T=0 (code_edit for copy-speculation check)
        ("c1_nothink_t0_code_edit", [{"role": "user", "content": CODE_EDIT_PROMPT}], 700, False, None, 0.0, 1.0, None),
    ]
    for name, msgs, max_tok, think, eff, temp, tp, seed in c1_cases:
        r = stream_chat(msgs, max_tok, thinking=think, effort=eff, temperature=temp, top_p=tp, seed=seed)
        results["cases"][name] = r
        print(
            f"{name:26s}  tok={r['completion_tokens']:4d}  ttft={r['ttft_s']:5.3f}s  "
            f"dec={r['dec_tps']:6.2f} tok/s  wall={r['wall_tps']:6.2f} tok/s  sha={r['sha']}",
            flush=True,
        )

    # 5. C2 concurrent: 2 simultaneous streams (prose 600 + code 800, thinking=True, effort=high, T=0)
    print("Running C2 concurrent...", flush=True)
    t_c2_0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(stream_chat, [{"role": "user", "content": PROSE_PROMPT + " Focus on Intel and ARM designs."}], 600, True, "high", 0.0, 1.0, None)
        f2 = ex.submit(stream_chat, [{"role": "user", "content": CODE_PROMPT + " Use sqlite3-like page checksums."}], 800, True, "high", 0.0, 1.0, None)
        r1, r2 = f1.result(), f2.result()
    c2_wall = time.perf_counter() - t_c2_0
    c2_agg = (r1["completion_tokens"] + r2["completion_tokens"]) / c2_wall
    results["cases"]["c2_high_t0"] = {
        "stream1_prose": r1,
        "stream2_code": r2,
        "wall_s": round(c2_wall, 3),
        "total_completion_tokens": r1["completion_tokens"] + r2["completion_tokens"],
        "agg_wall_tps": round(c2_agg, 2),
        "sum_dec_tps": round(r1["dec_tps"] + r2["dec_tps"], 2),
    }
    print(
        f"c2_high_t0                  s1={r1['dec_tps']:6.2f}  s2={r2['dec_tps']:6.2f}  "
        f"agg_wall={c2_agg:6.2f} tok/s  (wall={c2_wall:.2f}s)",
        flush=True,
    )

    # 6. Cold prefill (~16K tokens) + Turn-2 conversation resumption
    print("Running 16K prefill + resumption...", flush=True)
    doc_lines = []
    for i in range(420):
        doc_lines.append(
            f"Record #{i:04d}: subsystem=scheduler_{i%17} latency_us={120 + (i*37)%900} "
            f"queue_depth={(i*13)%64} status={'OK' if i != 287 else 'CRITICAL_STALL_CODE_9941'} "
            f"note=ring_buffer_epoch_{i*7} checksum={(i*2654435761) & 0xffffffff:08x}"
        )
    big_doc = "\n".join(doc_lines)
    t1_msgs = [
        {"role": "system", "content": "You are a precise log analysis assistant.\n\n" + big_doc},
        {"role": "user", "content": "Which record number has CRITICAL_STALL_CODE_9941, and what is its exact checksum? Answer in one short sentence."},
    ]
    r_cold = stream_chat(t1_msgs, 256, thinking=True, effort="high", temperature=0.0)
    t2_msgs = t1_msgs + [
        {"role": "assistant", "content": "Record #0287 has CRITICAL_STALL_CODE_9941."},
        {"role": "user", "content": "Now give me the latency_us and queue_depth of Record #0287 in one short sentence."},
    ]
    r_warm = stream_chat(t2_msgs, 256, thinking=True, effort="high", temperature=0.0)
    cold_prefill_tps = round(r_cold["prompt_tokens"] / r_cold["ttft_s"], 1) if r_cold["ttft_s"] > 0 else 0.0
    results["cases"]["prefill_16k_cold"] = {**r_cold, "prefill_tps": cold_prefill_tps}
    results["cases"]["resumption_16k_warm"] = r_warm
    print(
        f"prefill_16k_cold            prompt={r_cold['prompt_tokens']:5d}  ttft={r_cold['ttft_s']:5.3f}s  "
        f"prefill={cold_prefill_tps:7.1f} tok/s  dec={r_cold['dec_tps']:6.2f} tok/s",
        flush=True,
    )
    print(
        f"resumption_16k_warm         prompt={r_warm['prompt_tokens']:5d}  cached={r_warm['cached_tokens']:5d}  "
        f"ttft={r_warm['ttft_s']:5.3f}s  dec={r_warm['dec_tps']:6.2f} tok/s",
        flush=True,
    )

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
