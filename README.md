# pico-dgx-ds4 (Strictly Lossless 4× DGX Spark Fork)

Strictly lossless (`0.000000 nats` KL verified) TP=4 inference engine for `DeepSeek-V4.1-Flash-1017` on **4× NVIDIA DGX Spark (GB10 `sm_121a`)** over a switchless 200G ConnectX-7 RoCEv2 ring: 1M context, multi-user batching, DSpark speculative decoding, multimodal vision/video with prefix caching, and an OpenAI-compatible Rust HTTP frontend (`dsfront`).

---

## Verified Benchmarks (4× DGX Spark, 0.000000 nats KL)

Measured back-to-back on 4× NVIDIA DGX Spark (GB10 `sm_121a`, GPU clocks locked at **2.0 GHz**, switchless 200G ConnectX-7 like-port RoCEv2 ring, `DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8`, `--slots 4 --big-slots 4`, 1M context, `12 GiB/rank` session cache, self-distilled `main_plus_markov` `alpha=0.30` DSpark drafter). Raw harness and JSON telemetry: [`benchmarks/4x-dgx-spark-lossless-20261204/`](benchmarks/4x-dgx-spark-lossless-20261204/).

- **Exactness:** `max_kl = 0.000000 nats`, `max_lp_diff = 0.000000` vs baseline flags · **7/7** bit-identical core C1 SHAs (including `T=1.0` sampled runs) · **49/49** `dsfront` unit tests passing.
- **Fabric & Thermals:** **0** drops / **0** software packets across **>3.0 TB** ConnectX-7 ASIC hairpin traffic · `54–61 °C` GPU (`1976–1995 MHz`), `59.5–68.5 °C` sustained TSOC (down from `84–90 °C` via A725 core pinning).

| Workload | Baseline (`Picom-code/pico-dgx-ds4@922dddb`) | This Fork (Strictly Lossless) | Speedup | Parity |
|---|---:|---:|---:|:---:|
| **C1 Prose** (`thinking=on, high, T=0`) | 73.88 dec tok/s | **84.60 dec tok/s** | **+14.5%** | SHA MATCH |
| **C1 Code** (`thinking=on, high, T=0`) | 86.70 dec tok/s | **87.59 dec tok/s** | **+1.0%** | SHA MATCH |
| **C1 Code Edit** (`thinking=on, high, T=0`) | 77.85 dec tok/s | **98.34 dec tok/s** | **+26.3%** | SHA MATCH |
| **C1 Prose** (`thinking=on, max, T=0`) | 80.87 dec tok/s | **82.10 dec tok/s** | **+1.5%** | SHA MATCH |
| **C1 Code** (`thinking=on, max, T=0`) | 87.53 dec tok/s | **96.99 dec tok/s** | **+10.8%** | SHA MATCH |
| **C1 Prose** (`thinking=on, high, T=1.0`) | 75.02 dec tok/s | **75.41 dec tok/s** | **+0.5%** | SHA MATCH |
| **C1 Code** (`thinking=on, high, T=1.0`) | 70.29 dec tok/s | **84.63 dec tok/s** | **+20.4%** | SHA MATCH |
| **C1 Code Edit** (`thinking=off, T=0`) | 160.37 dec tok/s | **161.32 dec tok/s** | **+0.6%** | `0.0000` KL |
| **C2 Concurrent** (`thinking=on, high, T=0`) | 107.66 agg tok/s | **117.99 agg tok/s** | **+9.6%** | Lossless |
| **C4 Concurrent** (`thinking=on, high, T=0`) | 153.16 agg tok/s | **164.88 agg tok/s** | **+7.7%** | Lossless |
| **C4 Concurrent** (`thinking=off, T=0`) | 150.30 agg tok/s | **168.39 agg tok/s** | **+12.0%** | Lossless |
| **16K Cold Prefill** (`16,177` tok) | 8,883.6 tok/s (`1.821 s`) | **9,657.9 tok/s (`1.675 s`)** | **+8.7%** | `0.0000` KL |
| **Decode @ 16K Depth** | 117.64 dec tok/s | **137.78 dec tok/s** | **+17.1%** | `0.0000` KL |
| **4-Way Cold Burst** (`4× 659` tok, max TTFT) | 0.766 s | **0.413 s** | **1.85×** | Lossless |
| **4-Way Warm Burst** (`4× 9.3K` cached + `659` new) | 0.748 s | **0.421 s** | **1.78×** | Lossless |
| **Vision Turn-2 Follow-up** (6K ctx) | 1.72 s (`cached=0`) | **0.23 s (`cached=5928`)** | **7.48×** | Exact |
| **Vision Turn-2 Repeat** (6K ctx) | 1.21 s (`cached=0`) | **0.19 s (`cached=5948`)** | **6.37×** | Exact |

---

## Repository Layout

| Path | Contents |
|---|---|
| [`ds41f-4xgx10-switchless/engine/`](ds41f-4xgx10-switchless/engine/) | C++/CUDA (`sm_121a`) inference engine, RoCEv2 ring (`comm/`), `service.sh` launcher (`server/`) |
| [`ds41f-4xgx10-switchless/frontend/`](ds41f-4xgx10-switchless/frontend/) | Rust OpenAI-compatible HTTP server (`dsfront`) + unit tests |
| [`ds41f-4xgx10-switchless/tools/vision/`](ds41f-4xgx10-switchless/tools/vision/) | ViT sidecar encoder (`vision_encoder.py`, `video_frames.py`) |
| [`ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin`](ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin) | Pre-trained 64-unit confidence-gate MLP weights (required on all 4 ranks) |
| [`networking/`](networking/) | ConnectX-7 hardware ASIC hairpin scripts (cross-port & like-port), `cx7_tx_tag.c`, systemd unit |
| [`scripts/`](scripts/) | Strictly lossless launcher (`start-lossless.sh`) and stopper (`stop-lossless.sh`) |
| [`training/`](training/) | 4-Spark DSpark self-distillation (`train_dspark.py --exact-only`) & `cfmlp` training scripts |
| [`benchmarks/4x-dgx-spark-lossless-20261204/`](benchmarks/4x-dgx-spark-lossless-20261204/) | Reproducible benchmark harness (`bench_suite.py`, `extra_bench.py`) and raw baseline/final JSONs |
| [`CHANGES.md`](CHANGES.md) | Full changelog across upstream Pico v2 and this fork |

---

## Build & Run

### 1. Build Binaries

```bash
# Engine (C++/CUDA sm_121a)
cmake -S ds41f-4xgx10-switchless/engine -B ds41f-4xgx10-switchless/engine/build
cmake --build ds41f-4xgx10-switchless/engine/build -j4

# HTTP frontend (Rust)
(cd ds41f-4xgx10-switchless/frontend && cargo build --release -j4)
(cd ds41f-4xgx10-switchless/frontend && cargo test)

# ConnectX-7 hardware hairpin TX tagger (needed if using DSGB10_RING_DIRECT=3)
gcc -O2 -Wall networking/cx7_tx_tag.c -o networking/cx7_tx_tag -libverbs -lmlx5
```

Copy `ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin` to the same path on all 4 ranks (default: `~/dsgb10/cfmlp_cml.bin`); the engine exits at startup if `DSGB10_CF_MLP` is missing. Base weight conversion and Engram setup are documented in [`ds41f-4xgx10-switchless/README.md`](ds41f-4xgx10-switchless/README.md).

### 2. Configure ConnectX-7 ASIC Hairpin (Optional, Recommended)

Eliminates CPU relay hops on switchless 4-Spark rings (`DSGB10_RING_DIRECT=3`):

```bash
# Auto-detects cross-port (f0<->f1) vs like-port (p0-p0 / p1-p1) topology and writes networking/hairpin.conf
bash networking/generate-hairpin-conf.sh /path/to/fleet.conf
```

Copy `networking/{cx7_tx_tag,hairpin.conf,setup-nic-hairpin*.sh}` to all 4 Sparks and bring hairpin up on each node:

```bash
# Cross-port ring (f0 <-> f1):
sudo bash setup-nic-hairpin.sh up

# Like-port ring (p0 <-> p0 and p1 <-> p1, no recabling required):
sudo bash setup-nic-hairpin-likeport.sh up
```

For like-port rings, set per-rank NIC overrides in `fleet.conf` (`RANK<r>_NEXT_DEV0`, `RANK<r>_PREV_DEV0`, etc.) so `ring.cpp` / `fleet.cpp` bind the physical peer ports directly. Verify with `ring_test --direct 3 --rs-bal 1 --proxy-cpu 0` (expect 0 CPU relays, 0 drops, 0 software packets). For persistence across reboots, install [`networking/cx7-hairpin.service`](networking/cx7-hairpin.service).

### 3. Launch Strictly Lossless Stack

```bash
FLEET=/path/to/fleet.conf \
CKPT=/path/to/DeepSeek-V4.1-Flash-1017 \
./scripts/start-lossless.sh
```

Stop the service:

```bash
FLEET=/path/to/fleet.conf ./scripts/stop-lossless.sh
```

Common `start-lossless.sh` environment overrides:

| Variable | Default | Purpose |
|---|---|---|
| `FLEET` | `$REPO/fleet/homelab.conf` | 4-Spark fleet config |
| `CKPT` | `/var/tmp/models/DeepSeek-V4.1-Flash-1017` | Model checkpoint directory (contains `tokenizer.json` + ViT) |
| `LISTEN_ADDR` / `LISTEN_PORT` | `127.0.0.1 0.0.0.0` / `8000` | `dsfront` bind addresses & port |
| `DSGB10_KEY_FILE` | `none` | Path to bearer-token file, or `none` for unauthenticated private LAN |
| `SLOTS` / `BIG_SLOTS` | `4` / `4` | Concurrent KV slots (`BIG_SLOTS` hold up to 1M context) |
| `CF_MLP_FILE` | `~/dsgb10/cfmlp_cml.bin` | Learned verify-depth MLP weights (same path on all 4 ranks) |
| `DRAFT_WEIGHTS_TEMPLATE` | *(empty = base drafter)* | Optional distilled drafter path template, e.g. `~/dsgb10/weights/dspark-rank{rank}.mtp.dsw` |
| `DSGB10_PROXY_CPU` / `DSGB10_ENGRAM_CPU` | `0` / `10` | Cortex-A725 core pinning for RDMA proxy & Engram threads |
| `ENABLE_VISION` / `VISION_PORT` | `1` / `18950` | Launches `pico-vision` Docker sidecar on rank 0 |
| `USE_HAIRPIN` / `USE_WIDE` / `USE_BATCH_PREFILL` | `1` / `1` / `1` | Toggle lossless subsystems independently (`0` to disable) |

---

## Patches & Lossless Flag Reference

### Patches in This Fork

1. **Float32 Gumbel `+inf` sampling fix ([upstream PR #40](https://github.com/Picom-code/pico-dgx-ds4/pull/40)):** Fixes `unit() == 1.0f -> -logf(-logf(u)) == +inf` in `sample.cu` and `dspark.cu` (~1 corrupted token per 130 tokens at `T=1.0, top_p=1.0`). Replaced identically in both files with 32-bit uniform `x` and `-logf(-log1pf(-x))` (strictly finite in `[-2.8115, +22.8739]`).
2. **Strict `0.000000 nats` KL defaults:** `DSGB10_WIDE_BF16RS` now defaults to `0` (exact FP32 wire on wide reduce-scatter) in `model.cu`. `scripts/start-lossless.sh` explicitly pins `DSGB10_PF_DP=0` and `DSGB10_PF_ATTN32=0`.
3. **Like-port switchless ring + ASIC hairpin:** Per-rank `RANK<r>_NEXT_DEV<d>` / `PREV_DEV<d>` overrides in `ring.cpp` / `fleet.cpp` with `DSGB10_RING_DIRECT=3`, plus [`networking/setup-nic-hairpin-likeport.sh`](networking/setup-nic-hairpin-likeport.sh) and [`networking/generate-hairpin-conf.sh`](networking/generate-hairpin-conf.sh).
4. **Cortex-A725 thermal pinning:** `DSGB10_PROXY_CPU` and `DSGB10_ENGRAM_CPU` move busy-polling proxy/Engram threads off X925 P-cores (`84–90 °C -> 59.5–68.5 °C` sustained TSOC, zero throughput loss).
5. **`EFFORT_LEVELS` & private-LAN auth:** Aligns `dsfront` reasoning effort tiers (`medium=62`, `high=75`, `xhigh=88`, `ultra=95`, `max=100`) and allows `DSGB10_KEY_FILE=none` in `service.sh`.
6. **Lossless DSpark self-distillation (`--exact-only`):** [`training/train_dspark.py`](training/train_dspark.py) adds `--exact-only` to optimize and select checkpoints strictly by exact lossless acceptance length (`exact_len`).

### Flag Safety Matrix (Verified via Live `top_logprobs` KL Audit)

| Flag | Setting | Verified Impact |
|---|---|---|
| `DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1` | **Safe (On)** | `0.000000 nats` KL — ConnectX-7 hardware ASIC hairpin (use `=2` on switched fabrics) |
| `DSGB10_PF_SH=1`, `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MHC_R=16`, `DSGB10_PF_RSB=16,8,8` | **Safe (On)** | `0.000000 nats` KL — overlapped shared expert & 1-wave mHC prefill |
| `DSGB10_WIDE=64`, `DSGB10_HEAD_GEMM=1`, `DSGB10_WIDE_PIPE=4`, `DSGB10_WIDE_ATTN_PIPE=2`, `DSGB10_WIDE_BF16RS=0` | **Safe (On)** | `0.000000 nats` KL — lossless wide decode with FP32 reduce-scatter |
| `DSGB10_DRAFT_FP4=111`, `--draft-head4 --draft-markov8`, `DSGB10_CF_MLP`, `DSGB10_CERT=1`, `DSGB10_COPY=1` | **Safe (On)** | `0.000000 nats` KL — proposals only; verifier remains exact |
| `DSGB10_BATCH_PREFILL=1024,4`, `DSGB10_BATCH_PREFILL_PACKED=1`, `DSGB10_BATCH_PREFILL_WARM=1`, `DSGB10_BATCH_PREFILL_MINTOK=64` | **Safe (On)** | `0.000000 nats` KL — 1.8× faster 4-way cold/warm burst TTFT |
| `DSGB10_PF_DP=1` | **DO NOT ENABLE** | **Lossy (`0.024921 nats` KL / `1.560` max logprob shift)** even with `--exact` and `PF_TUNE=""` |
| `DSGB10_WIDE_BF16RS=1` | **DO NOT ENABLE** | Lossy BF16 wire quantization on wide reduce-scatter |
| `DSGB10_PF_ATTN32=1`, `DSGB10_PF_MOE_AT=1`, `DSGB10_OEA=...` | **DO NOT ENABLE** | Lossy prefill/MoE approximations |

---

## API & Client Surface (`dsfront`)

- **Endpoints:** `POST /v1/chat/completions` (streaming & non-streaming), `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`.
- **Sampling & diagnostics:** `temperature`, `top_p`, `seed`, `logprobs`, `top_logprobs`, `max_tokens`.
- **Structured output & tools:** `tools`, `tool_choice` (`auto`, `none`, `required`, or named function), `response_format` (`json_object`, `json_schema`) with streaming `JsonFenceFilter`.
- **Reasoning control:** `reasoning_effort` (`medium=62`, `high=75`, `xhigh=88`, `ultra=95`, `max=100`) and thinking toggle.
- **Fast edits:** `prediction` field enables copy-draft acceleration (`DSGB10_COPY=1`, up to 64 verified rows/step, bit-exact).
- **Multimodal:** `image_url` (`data:` base64 or `http(s):` URL, up to 100 images/request; video frame extraction via `video_frames.py`). Vision Prefix Caching + inline ViT LRU cache image embeddings across multi-turn sessions (`6.4–7.5×` faster follow-up TTFT).

---

## Training & Verification

- **DSpark drafter self-distillation:** See [`training/README.md`](training/README.md). Use `training/train_dspark.py --exact-only` to maximize lossless acceptance without trading away exact-match quality.
- **Benchmark reproduction:** Run [`benchmarks/4x-dgx-spark-lossless-20261204/bench_suite.py`](benchmarks/4x-dgx-spark-lossless-20261204/bench_suite.py) and [`extra_bench.py`](benchmarks/4x-dgx-spark-lossless-20261204/extra_bench.py) against your endpoint, or [`tools/bench/bench.py`](tools/bench/bench.py) for upstream-compatible C1/C16 runs.

---

## Deep Technical Documentation

| Document | Topic |
|---|---|
| [`ds41f-4xgx10-switchless/README.md`](ds41f-4xgx10-switchless/README.md) | Base cluster setup, weight conversion (`dsw_convert`), Engram NVMe shards |
| [`ds41f-4xgx10-switchless/docs/engine.md`](ds41f-4xgx10-switchless/docs/engine.md) | Engine architecture, kernel specs, memory layout |
| [`ds41f-4xgx10-switchless/docs/ring.md`](ds41f-4xgx10-switchless/docs/ring.md) | Switchless 4× ConnectX-7 RoCEv2 ring & collectives |
| [`ds41f-4xgx10-switchless/docs/wide64.md`](ds41f-4xgx10-switchless/docs/wide64.md) | Wide-step (17–64 row) multi-user decode design |
| [`ds41f-4xgx10-switchless/docs/vision.md`](ds41f-4xgx10-switchless/docs/vision.md) | ViT sidecar protocol, image/video limits, prefix caching |
| [`ds41f-4xgx10-switchless/docs/copy.md`](ds41f-4xgx10-switchless/docs/copy.md) | Copy drafts & `prediction` acceleration |
| [`ds41f-4xgx10-switchless/docs/stack4.md`](ds41f-4xgx10-switchless/docs/stack4.md) / [`stack5.md`](ds41f-4xgx10-switchless/docs/stack5.md) | 4-bit draft head, `cfmlp`, certified LM head, direct collectives |
| [`ds41f-4xgx10-switchless/docs/protocol.md`](ds41f-4xgx10-switchless/docs/protocol.md) / [`operations.md`](ds41f-4xgx10-switchless/docs/operations.md) | Frontend–engine IPC protocol and operational runbook |

---

## Attribution & License

All code in this repository is **MIT licensed** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). No model weights are included.

- **Andy Shu ([`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)):** Original from-scratch C++/CUDA/Rust inference engine, switchless 4× ConnectX-7 RoCEv2 ring runtime, GB10 `sm_121a` kernels, Engram NVMe tables, and DSpark speculative decoding.
- **Patrick Moorhead ([`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)):** Pico v2 (`922dddb1`) — 1M context, multi-user batching, wide-step decode, copy drafts & `prediction`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, and multimodal vision/video sidecar.
- **Michael De Blok / Bonelli Systems ([`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark)):** ConnectX-7 hardware ASIC hairpin kit (`DSGB10_RING_DIRECT=3`, `networking/`), overlapped DP shared expert (`DSGB10_PF_SH=1`) and 1-wave mHC prefill (`PF_MHC_R=16`), collision-free Vision Prefix Caching + inline ViT LRU, hardened `dsfront` OpenAI API (`logprobs`, `tool_choice`, `response_format`, `JsonFenceFilter`), lossless wide decode kernels (`HEAD_GEMM=1`, `WIDE_PIPE=4`, `WIDE_ATTN_PIPE=2`, `DRAFT_FP4=111`), packed cold & warm/CED burst prefill, and 4-Spark DSpark self-distillation pipeline (`training/`).
- **MiaAI-Lab:** Upstream pull requests for thinking options, 100-image requests, and video input.
- **DeepSeek AI:** `DeepSeek-V4.1-Flash-1017` reference implementation (`ds41f-4xgx10-switchless/ref/`), architecture, and `encoding-1017`.
