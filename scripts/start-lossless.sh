#!/bin/bash
# Start strictly-lossless (0.0000 nats KL verified) pico-dgx-ds4 on 4x DGX Spark.
#
# All opt-in lossy optimizations are kept OFF; DSGB10_PF_DP=0 avoids the 0.025-nat KL
# regression measured in upstream spark-max DP prefill, and DSGB10_WIDE_BF16RS=0
# preserves exact FP32 reduce-scatter on wide decode.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${PICO_REPO:-$ROOT/ds41f-4xgx10-switchless}"
CKPT="${CKPT:-/var/tmp/models/DeepSeek-V4.1-Flash-1017}"
FLEET_FILE="${FLEET:-$REPO/fleet/homelab.conf}"

LISTEN_ADDR="${LISTEN_ADDR:-127.0.0.1 0.0.0.0}"
LISTEN_PORT="${LISTEN_PORT:-8000}"
MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash}"
API_KEY_FILE="${DSGB10_KEY_FILE:-none}"

USE_HAIRPIN="${USE_HAIRPIN:-1}"
USE_WIDE="${USE_WIDE:-1}"
USE_DRAFT_FP4="${USE_DRAFT_FP4:-111}"
USE_BATCH_PREFILL="${USE_BATCH_PREFILL:-1}"
ENABLE_VISION="${ENABLE_VISION:-1}"
VISION_PORT="${VISION_PORT:-18950}"

CF_MLP_FILE="${CF_MLP_FILE:-$HOME/dsgb10/cfmlp_cml.bin}"
DRAFT_WEIGHTS_TEMPLATE="${DRAFT_WEIGHTS_TEMPLATE:-}"
SLOTS="${SLOTS:-4}"
BIG_SLOTS="${BIG_SLOTS:-4}"
PROXY_CPU="${DSGB10_PROXY_CPU:-0}"
ENGRAM_CPU="${DSGB10_ENGRAM_CPU:-10}"

if [ "$ENABLE_VISION" = "1" ] && ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx pico-vision; then
  docker rm -f pico-vision >/dev/null 2>&1 || true
  docker run -d \
    --name pico-vision \
    --restart unless-stopped \
    --gpus all \
    --network host \
    -v "$CKPT:/model:ro" \
    -v "$REPO/tools/vision/vision_encoder.py:/app/vision_encoder.py:ro" \
    --entrypoint python3 \
    nvcr.io/nvidia/pytorch:26.07-py3 \
    /app/vision_encoder.py \
      --model /model \
      --host 127.0.0.1 \
      --port "$VISION_PORT" \
      --max-images 100 \
      --max-rows 40000 \
      --idle-unload-s 300 >/dev/null
  for _ in $(seq 1 30); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', int('$VISION_PORT')), 1); s.close()" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
fi

ARGS=(
  --max-ctx 1048576 --slots "$SLOTS" --big-slots "$BIG_SLOTS" --disk-gib 32 --keep-days 7
  --draft-head4 --draft-markov8
  --setenv "DSGB10_PROXY_CPU=$PROXY_CPU"
  --setenv "DSGB10_ENGRAM_CPU=$ENGRAM_CPU"
  --setenv DSGB10_HEAD4_C1=1
  --setenv "DSGB10_CF_MLP=$CF_MLP_FILE"
  --setenv DSGB10_CF_ALPHA=1.0
  --setenv DSGB10_CERT=1
  --setenv DSGB10_BUDGET=1
  --setenv DSGB10_END_EARLY=1
  --setenv DSGB10_REUSE_EXACT=1
  --setenv DSGB10_DRAFT_MAX=7
  --setenv DSGB10_DRAFT_DYN=5
  --setenv DSGB10_GATE_SEP=1
  --setenv DSGB10_GSAMPLE=1
  --setenv DSGB10_GCOUPLE=0.8
  --setenv DSGB10_COPY=1
  --setenv DSGB10_COPY_ROWS=64
  --setenv DSGB10_COPY_ENTER=32
  --setenv DSGB10_COPY_SHARED=0
  --setenv DSGB10_EXACT_SOLO=136
  --setenv DSGB10_NORM_EXACT=1
  --setenv DSGB10_WIDE_EXACT=95
  --setenv DSGB10_WIDE_EXACT_MT=2
  --setenv DSGB10_COPY_SW=1
  --setenv DSGB10_COPY_DELTA=1
  # Strictly bit-exact prefill (0.000000 nats KL verified; PF_DP=0 avoids 0.025-nat DP bug)
  --setenv DSGB10_PF_TUNE=hc,small,down
  --setenv DSGB10_PF_DP=0
  --setenv DSGB10_PF_SH=1
  --setenv DSGB10_PF_ATTN32=0
  --setenv DSGB10_PF_MOE_AT=0
  --setenv DSGB10_PF_RSB=16,8,8
  --setenv DSGB10_PF_MHC_PARTS=1
  --setenv DSGB10_PF_MHC_R=16
  --setenv "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
  --setenv DSGB10_WIDE_BF16RS=0
)

if [ "$USE_HAIRPIN" = "1" ]; then
  ARGS+=(--setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1)
fi

if [ "$USE_WIDE" = "1" ]; then
  ARGS+=(
    --setenv DSGB10_WIDE=64
    --setenv DSGB10_WIDE_SH=1
    --setenv DSGB10_WIDE_AR=2
    --setenv DSGB10_WIDE_COST=24,2.2,57,1.1
    --setenv DSGB10_HEADG=2
    --setenv DSGB10_HEAD_GEMM=1
    --setenv DSGB10_WIDE_PIPE=4
    --setenv DSGB10_WIDE_ATTN_PIPE=2
    --setenv DSGB10_WIDE_PIPE_BLOCKS=12
    --setenv DSGB10_WIDE_ATTN_SPLITS=1
  )
fi

if [ "$USE_DRAFT_FP4" != "0" ]; then
  ARGS+=(--setenv "DSGB10_DRAFT_FP4=$USE_DRAFT_FP4")
fi

if [ "$USE_BATCH_PREFILL" = "1" ]; then
  ARGS+=(
    --setenv DSGB10_BATCH_PREFILL=1024,4
    --setenv DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35
    --setenv DSGB10_BATCH_PREFILL_PACKED=1
    --setenv DSGB10_BATCH_PREFILL_WARM=1
    --setenv DSGB10_BATCH_PREFILL_MAXLEN=1024
    --setenv DSGB10_BATCH_PREFILL_MINTOK=64
  )
fi

if [ -n "$DRAFT_WEIGHTS_TEMPLATE" ]; then
  ARGS+=(--draft-weights "$DRAFT_WEIGHTS_TEMPLATE")
fi

export FLEET="$FLEET_FILE"
export DSGB10_ADDR="$LISTEN_ADDR"
export DSGB10_PORT="$LISTEN_PORT"
export DSGB10_KEY_FILE="$API_KEY_FILE"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-12}"
export MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-95}"
export DSGB10_ENGINE_ARGS="${ARGS[*]} ${PICO_EXTRA:-}"
export DSGB10_FRONT_ARGS="--tokenizer $CKPT/tokenizer.json \
  --model-name $MODEL_NAME \
  --encoding 1017 \
  --thinking \
  --effort 100 \
  --max-tokens 65536 \
  --temperature 1.0 \
  --top-p 1.0 \
  --prediction \
  --max-body-mb 256 \
  --max-image-rows-in-flight 40000"
[ "$ENABLE_VISION" = "1" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --vision-addr 127.0.0.1:$VISION_PORT"

exec "$REPO/engine/server/service.sh" start
