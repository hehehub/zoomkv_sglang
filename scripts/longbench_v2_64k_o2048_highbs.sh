#!/usr/bin/env bash
# LongBench-v2 accuracy and speed. Qwen3-4B, TP=2. No nsys.
# Prompt cap 65536, generation 2048.
# ZoomKV offload batch 16: a 64k batch of 16 already reached 158 GiB
# of the 180 GiB host cgroup and still staged the Quest index onto the GPU.
# Full attention stays at batch 2. Custom all-reduce stays on.
#
# ZoomKV prefills one request at a time. A packed ragged prefill skips
# offload, then the decode hold allocates a KV page per sleep and the
# token table index goes out of bounds.
#
#   bash /root/zoomkv_sglang/scripts/longbench_v2_64k_o2048_highbs.sh
#   MODE=zoomkv bash /root/zoomkv_sglang/scripts/longbench_v2_64k_o2048_highbs.sh
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
TP=2
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e/longbench_v2_64k_o2048_highbs}
DATASET=${DATASET:-$ROOT/datasets/longbench_v2.jsonl}
MAX_TOKENS=2048
MAX_PROMPT_TOKENS=65536
CONTEXT=$((MAX_PROMPT_TOKENS + MAX_TOKENS + 256))
ZOOMKV_BATCH=16
FULLATTN_BATCH=2
MODE=${MODE:-both}
SERVER_PID=""

set +u
source /root/env/zoomkv_sglang/bin/activate
set -u
export LD_LIBRARY_PATH="/root/env/zoomkv_sglang/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME=/root/env/zoomkv_sglang
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
cd "$ROOT"
mkdir -p "$OUT_DIR"

stop_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  pkill -f "sglang.launch_server" 2>/dev/null || true
  sleep 3
}
trap stop_server EXIT

run_one() {
  local mode="$1"
  local batch="$2"
  local max_tokens="$3"
  local log="$OUT_DIR/longbench_v2_${mode}.log"
  echo "======== ${mode} batch=${batch} ========"
  stop_server
  : >"$log"

  local -a env_extra=()
  local -a attn=()
  if [[ "$mode" == "zoomkv" ]]; then
    env_extra=(
      SGLANG_PLUGINS=sglang_zoomkv
      SGLANG_ZOOMKV_OFFLOAD=true
      SGLANG_ZOOMKV_DENSE_PREFILL=1
      SGLANG_ZOOMKV_SERIAL_PREFILL=1
      SGLANG_ZOOMKV_PREFILL_COHORT="$batch"
      SGLANG_ZOOMKV_FINAL_TOPK=100
      SGLANG_ZOOMKV_GRAPH_CAPACITY="$MAX_PROMPT_TOKENS"
      SGLANG_ZOOMKV_COMPACT=0
      POLAR_QUEST_CHUNK=16
      POLAR_QUEST_LARGE_RATIO=0.4
      POLAR_CDS_DENSE_RATIO=0.1
    )
    attn=(
      --prefill-attention-backend zoomkv
      --decode-attention-backend zoomkv
      --prefill-max-requests 1
    )
  elif [[ "$mode" == "fullattn" ]]; then
    env_extra=(
      SGLANG_PLUGINS=none
    )
    attn=(
      --prefill-attention-backend flashinfer
      --decode-attention-backend flashinfer
    )
  else
    echo "FAIL unknown mode ${mode}"
    return 1
  fi

  env \
    SGLANG_ZOOMKV_FALLBACK_BACKEND=flashinfer \
    SGLANG_ZOOMKV_MAX_NEW_TOKENS="$MAX_TOKENS" \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    "${env_extra[@]}" \
    python -m sglang.launch_server \
      --model-path "$MODEL" \
      --host 127.0.0.1 --port "$PORT" \
      --dtype bfloat16 \
      --tp-size "$TP" \
      --context-length "$CONTEXT" \
      --max-total-tokens "$max_tokens" \
      --max-running-requests "$batch" \
      --chunked-prefill-size -1 \
      --max-prefill-tokens "$MAX_PROMPT_TOKENS" \
      --mem-fraction-static 0.75 \
      --page-size 1 \
      --disable-radix-cache \
      --cuda-graph-backend-decode full \
      --cuda-graph-max-bs-decode "$batch" \
      --json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":40960}}' \
      "${attn[@]}" \
      >>"$log" 2>&1 &
  SERVER_PID=$!

  local ready=0
  local _
  for _ in $(seq 1 900); do
    if grep -q "The server is fired up and ready to roll" "$log"; then
      ready=1
      break
    fi
    if grep -qE "CUDA out of memory|Scheduler hit an exception" "$log"; then
      echo "FAIL ${mode}: server error, see $log"
      tail -n 30 "$log"
      return 1
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "FAIL ${mode}: server exited, see $log"
      tail -n 30 "$log"
      return 1
    fi
    sleep 2
  done
  if [[ "$ready" != "1" ]]; then
    echo "FAIL ${mode}: server not ready, see $log"
    tail -n 30 "$log"
    return 1
  fi

  python -m sglang.test.run_eval \
    --eval-name longbench_v2 \
    --dataset-path "$DATASET" \
    --host 127.0.0.1 --port "$PORT" \
    --model "$MODEL" \
    --num-threads "$batch" \
    --max-tokens "$MAX_TOKENS" \
    --temperature 0 \
    --chat-template-kwargs '{"enable_thinking": false}' \
    --max-context-length "$MAX_PROMPT_TOKENS" \
    >>"$log" 2>&1 &
  local eval_pid=$!
  while kill -0 "$eval_pid" 2>/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "FAIL ${mode}: server died during eval, see $log"
      kill "$eval_pid" 2>/dev/null || true
      wait "$eval_pid" 2>/dev/null || true
      tail -n 40 "$log"
      return 1
    fi
    sleep 5
  done
  wait "$eval_pid"
  local client=$?
  if [[ "$client" != "0" ]]; then
    echo "FAIL ${mode}: eval exit ${client}, see $log"
    tail -n 40 "$log"
    return 1
  fi
  echo "OK ${mode}, log=$log"
  grep -E "score|Total latency|Output throughput" "$log" | tail -n 20
  return 0
}

if [[ ! -f "$DATASET" ]]; then
  echo "FAIL dataset not found: $DATASET"
  exit 1
fi

# One full prefill must fit. Sixteen full 64k sequences do not.
ZOOMKV_POOL=$((MAX_PROMPT_TOKENS + ZOOMKV_BATCH * MAX_TOKENS + 16384))
FULLATTN_POOL=$((FULLATTN_BATCH * (MAX_PROMPT_TOKENS + MAX_TOKENS) + 8192))

echo "LongBench-v2 model=$MODEL prompt_cap=$MAX_PROMPT_TOKENS max_tokens=$MAX_TOKENS"
echo "zoomkv batch=$ZOOMKV_BATCH pool=$ZOOMKV_POOL"
echo "fullattn batch=$FULLATTN_BATCH pool=$FULLATTN_POOL"
echo "dataset=$DATASET mode=$MODE"
if [[ "$MODE" == "both" ]]; then
  : >"$OUT_DIR/longbench_v2_status.txt"
fi

run_one zoomkv "$ZOOMKV_BATCH" "$ZOOMKV_POOL"
echo "zoomkv $?" >>"$OUT_DIR/longbench_v2_status.txt"
if [[ "$MODE" != "zoomkv" ]]; then
  run_one fullattn "$FULLATTN_BATCH" "$FULLATTN_POOL"
  echo "fullattn $?" >>"$OUT_DIR/longbench_v2_status.txt"
fi

echo "status=$OUT_DIR/longbench_v2_status.txt"
cat "$OUT_DIR/longbench_v2_status.txt"
