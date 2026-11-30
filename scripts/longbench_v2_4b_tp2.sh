#!/usr/bin/env bash
# LongBench-v2 accuracy on Qwen3-4B, TP=2.
# The dataset has 503 questions. This script sends them one at a time.
# Questions longer than 131072 tokens are skipped.
#
#   bash scripts/longbench_v2_4b_tp2.sh
#   NUM_EXAMPLES=8 bash scripts/longbench_v2_4b_tp2.sh
#   MODE=both bash scripts/longbench_v2_4b_tp2.sh
#
# MODE=zoomkv is the sparse offload run. MODE=both adds a FlashInfer full
# attention run with the same questions, so the two scores can be compared.
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
TP=2
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e/longbench_v2}
DATASET=${DATASET:-$ROOT/datasets/longbench_v2.jsonl}
MODE=${MODE:-zoomkv}
MAX_TOKENS=${MAX_TOKENS:-128}
CONTEXT=131360
MAX_PROMPT_TOKENS=131072
# One request only. Leaving this unset makes SGLang reserve about 75% of the
# 40GB card for the KV pool, and a long prefill then has no room for the MLP
# activation. 128k already fits in about 9GB of KV.
MAX_TOTAL_TOKENS=$((MAX_PROMPT_TOKENS + MAX_TOKENS + 4096))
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
  local log="$OUT_DIR/longbench_v2_${mode}.log"
  echo "======== ${mode} ========"
  stop_server
  : >"$log"

  local -a env_extra=()
  local -a attn=()
  if [[ "$mode" == "zoomkv" ]]; then
    env_extra=(
      SGLANG_ZOOMKV_OFFLOAD=true
      SGLANG_ZOOMKV_PREFILL_ALL_FIRST=1
      SGLANG_ZOOMKV_PREFILL_COHORT=1
      SGLANG_ZOOMKV_FINAL_TOPK=100
      SGLANG_ZOOMKV_GRAPH_CAPACITY=131072
      POLAR_QUEST_CHUNK=16
      POLAR_QUEST_LARGE_RATIO=0.4
      POLAR_CDS_DENSE_RATIO=0.15
    )
    attn=(
      --prefill-attention-backend zoomkv
      --decode-attention-backend zoomkv
    )
  elif [[ "$mode" == "fullattn" ]]; then
    env_extra=(
      SGLANG_ZOOMKV_OFFLOAD=false
      SGLANG_ZOOMKV_PREFILL_ALL_FIRST=0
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
    SGLANG_PLUGINS=sglang_zoomkv \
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
      --max-total-tokens "$MAX_TOTAL_TOKENS" \
      --max-running-requests 1 \
      --chunked-prefill-size -1 \
      --max-prefill-tokens "$MAX_PROMPT_TOKENS" \
      --mem-fraction-static 0.75 \
      --page-size 1 \
      --disable-radix-cache \
      --disable-custom-all-reduce \
      --cuda-graph-backend-decode full \
      --cuda-graph-max-bs-decode 1 \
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

  local -a limit=()
  if [[ -n "${NUM_EXAMPLES:-}" ]]; then
    limit=(--num-examples "$NUM_EXAMPLES")
  fi
  python -m sglang.test.run_eval \
    --eval-name longbench_v2 \
    --dataset-path "$DATASET" \
    --host 127.0.0.1 --port "$PORT" \
    --model "$MODEL" \
    --num-threads 1 \
    --max-tokens "$MAX_TOKENS" \
    --temperature 0 \
    --chat-template-kwargs '{"enable_thinking": false}' \
    --max-context-length "$MAX_PROMPT_TOKENS" \
    "${limit[@]}" \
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
  grep -E "score|Total latency" "$log" | tail -n 20
  return 0
}

if [[ ! -f "$DATASET" ]]; then
  echo "FAIL dataset not found: $DATASET"
  exit 1
fi
echo "LongBench-v2 model=$MODEL mode=$MODE max_tokens=$MAX_TOKENS dataset=$DATASET"
echo "503 questions are sent one by one. A question over ${MAX_PROMPT_TOKENS} tokens is skipped."
: >"$OUT_DIR/longbench_v2_status.txt"

if [[ "$MODE" == "both" ]]; then
  modes=(zoomkv fullattn)
elif [[ "$MODE" == "zoomkv" || "$MODE" == "fullattn" ]]; then
  modes=("$MODE")
else
  echo "FAIL MODE must be zoomkv, fullattn, or both"
  exit 1
fi

for mode in "${modes[@]}"; do
  run_one "$mode"
  echo "$mode $?" >>"$OUT_DIR/longbench_v2_status.txt"
done

echo "status=$OUT_DIR/longbench_v2_status.txt"
cat "$OUT_DIR/longbench_v2_status.txt"
