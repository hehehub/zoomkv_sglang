#!/usr/bin/env bash
# Decode sweep on Qwen3-4B, TP=2.
# Prefill attention is dense FlashInfer. Decode is ZoomKV.
# Requests prefill one at a time. Decode starts only after the whole batch
# has finished prefill, then runs as one batch.
#
# One cell, speed only:
#   BATCH=2 LEN=8192 NSYS=0 bash scripts/decode_dense_prefill_4b_tp2.sh
# One cell, nsys around that same request:
#   BATCH=2 LEN=8192 NSYS=1 bash scripts/decode_dense_prefill_4b_tp2.sh
# The grid the teacher asked for (batch 1, 2, 4 × 1k/2k/8k/16k/32k × speed and nsys):
#   RUN_ALL=1 bash scripts/decode_dense_prefill_4b_tp2.sh
#
# LEN is both the input length and the output length.
# Batch 4 is the higher batch that still has a chance at 32k on 40GB.
# A larger batch is BATCHES="1 2 8".
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
TP=2
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e/decode_dense_prefill}
SUMMARY="$OUT_DIR/summary.tsv"
SERVER_PID=""
NSYS_SESSION=""
NSYS_REPORT_BASE=""

set +u
source /root/env/zoomkv_sglang/bin/activate
set -u
export LD_LIBRARY_PATH="/root/env/zoomkv_sglang/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME=/root/env/zoomkv_sglang
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
cd "$ROOT"
mkdir -p "$OUT_DIR"
if [[ ! -f "$SUMMARY" ]]; then
  printf "tag\tbatch\tlen\tnsys\tlatency_s\ttpot_ms\tdecode_tok_s\toutput_tok_s\tjsonl\n" >"$SUMMARY"
fi

stop_profiled_app() {
  local root="$1"
  local pid comm
  while read -r pid comm; do
    [[ -z "${pid:-}" ]] && continue
    case "$comm" in
      *nsys*|*env*)
        stop_profiled_app "$pid"
        ;;
      *)
        kill -TERM "$pid" 2>/dev/null || true
        ;;
    esac
  done < <(ps -o pid=,comm= --ppid "$root")
}

stop_server() {
  local report="$NSYS_REPORT_BASE"
  if [[ -n "${NSYS_SESSION}" ]]; then
    local stop_log="${report:-/tmp/zoomkv_nsys}.nsys-stop.log"
    echo "nsys stop ${NSYS_SESSION}"
    nsys stop --session "$NSYS_SESSION" >"$stop_log" 2>&1 || true
    NSYS_SESSION=""
  fi
  if [[ -n "$report" && -n "${SERVER_PID}" && ! -f "${report}.nsys-rep" ]]; then
    # The report is written by the nsys process after the server exits.
    # Killing that process directly cuts off a multi-GB .nsys-rep.
    stop_profiled_app "$SERVER_PID"
    local _
    for _ in $(seq 1 5400); do
      if [[ -f "${report}.nsys-rep" ]]; then
        break
      fi
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        sleep 2
        break
      fi
      sleep 2
    done
  fi
  if [[ -n "$report" ]]; then
    if [[ -f "${report}.nsys-rep" ]]; then
      echo "nsys report ready: ${report}.nsys-rep"
    else
      echo "WARN nsys report was not written: ${report}.nsys-rep"
    fi
    NSYS_REPORT_BASE=""
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  sleep 3
}

wait_ready() {
  local log="$1"
  local ready=0
  local _
  for _ in $(seq 1 900); do
    if grep -q "The server is fired up and ready to roll" "$log"; then
      ready=1
      break
    fi
    if grep -qE "CUDA out of memory|Scheduler hit an exception" "$log"; then
      return 1
    fi
    if [[ -n "${SERVER_PID}" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      return 1
    fi
    sleep 2
  done
  [[ "$ready" == "1" ]]
}

run_cell() {
  local batch="$1"
  local len="$2"
  local nsys="$3"
  local out_len="${OUT_LEN:-$len}"
  local tag="b${batch}_l${len}_nsys${nsys}"
  local log="$OUT_DIR/${tag}.log"
  local jsonl="$OUT_DIR/${tag}.jsonl"
  local context=$((len + len + 256))
  # One full prompt, plus generated tokens for the whole decode batch.
  local max_tokens=$((len + batch * len + 8192))
  local -a yarn=()
  local allow_long=0
  if (( context > 40960 )); then
    allow_long=1
    yarn=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":40960}}')
  fi

  echo "======== ${tag} ========"
  stop_server
  : >"$log"

  local -a prefix=()
  if [[ "$nsys" == "1" ]]; then
    if ! command -v nsys >/dev/null 2>&1; then
      echo "FAIL ${tag}: nsys not found"
      return 1
    fi
    NSYS_SESSION="zoom_${tag}"
    NSYS_REPORT_BASE="$OUT_DIR/${tag}"
    prefix=(
      nsys launch "--session-new=$NSYS_SESSION"
      --trace=cuda,nvtx
      --cuda-graph-trace=node
      --trace-fork-before-exec=true
    )
  fi

  local -a cmd=(
    env
    SGLANG_PLUGINS=sglang_zoomkv
    SGLANG_ZOOMKV_OFFLOAD=true
    SGLANG_ZOOMKV_DENSE_PREFILL=1
    SGLANG_ZOOMKV_SERIAL_PREFILL=1
    SGLANG_ZOOMKV_PREFILL_COHORT="$batch"
    SGLANG_ZOOMKV_FINAL_TOPK=100
    SGLANG_ZOOMKV_MAX_NEW_TOKENS="$len"
    SGLANG_ZOOMKV_FULL_ATTENTION_THRESHOLD=0
    SGLANG_ZOOMKV_FALLBACK_BACKEND=flashinfer
    POLAR_QUEST_CHUNK=16
    POLAR_QUEST_LARGE_RATIO=0.4
    POLAR_CDS_DENSE_RATIO=0.15
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="$allow_long"
  )
  if [[ "$nsys" == "1" ]]; then
    cmd+=(SGLANG_ZOOMKV_NVTX_HOST=1)
    cmd+=("${prefix[@]}")
  fi
  cmd+=(
    python -m sglang.launch_server
    --model-path "$MODEL"
    --host 127.0.0.1 --port "$PORT"
    --dtype bfloat16
    --context-length "$context"
    --max-total-tokens "$max_tokens"
    --mem-fraction-static 0.75
    --prefill-attention-backend zoomkv
    --decode-attention-backend zoomkv
    --cuda-graph-backend-decode full
    --cuda-graph-max-bs-decode "$batch"
    --disable-radix-cache
    --chunked-prefill-size -1
    --max-prefill-tokens "$len"
    --max-running-requests "$batch"
    --tp-size "$TP"
    --page-size 1
    --disable-custom-all-reduce
  )
  if (( ${#yarn[@]} )); then
    cmd+=("${yarn[@]}")
  fi
  "${cmd[@]}" >>"$log" 2>&1 &
  SERVER_PID=$!

  if ! wait_ready "$log"; then
    echo "FAIL ${tag}: server did not start, see $log"
    tail -n 20 "$log"
    return 1
  fi

  if [[ "$nsys" == "1" ]]; then
    nsys start --session "$NSYS_SESSION" --sample=none --cpuctxsw=none \
      --force-overwrite=true -o "$OUT_DIR/${tag}" >>"$log" 2>&1 || true
  fi

  if ! python -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port "$PORT" \
    --dataset-name random-ids --tokenize-prompt \
    --random-range-ratio 1.0 --seed 42 \
    --random-input-len "$len" --random-output-len "$out_len" \
    --num-prompts "$batch" --max-concurrency "$batch" \
    --warmup-requests 0 \
    --tag "$tag" \
    --output-file "$jsonl"
  then
    echo "FAIL ${tag}: client failed"
    return 1
  fi
  if ! grep -q "prefill attention is dense FlashInfer" "$log"; then
    echo "FAIL ${tag}: dense prefill switch did not announce, see $log"
    return 1
  fi
  if [[ "$nsys" == "1" ]] && ! grep -q "decode NVTX host ranges enabled" "$log"; then
    echo "FAIL ${tag}: decode NVTX host ranges did not load, see $log"
    return 1
  fi

  python - "$jsonl" "$tag" "$batch" "$len" "$nsys" "$SUMMARY" << 'PY'
import json, sys
path, tag, batch, length, nsys, summary = sys.argv[1:]
row = json.loads(open(path).readline())
tpot = float(row["mean_tpot_ms"])
decode = 1000.0 / tpot if tpot else 0.0
out = float(row.get("output_throughput", 0.0))
lat = float(row.get("duration", 0.0))
with open(summary, "a") as fh:
    fh.write(
        f"{tag}\t{batch}\t{length}\t{nsys}\t{lat:.3f}\t{tpot:.3f}\t{decode:.2f}\t{out:.3f}\t{path}\n"
    )
print(
    f"OK {tag}  latency={lat:.1f}s  tpot={tpot:.2f}ms  "
    f"decode={decode:.1f} tok/s  total_output={out:.2f} tok/s"
)
PY
}

trap 'stop_server; exit 130' INT TERM

if [[ "${RUN_ALL:-0}" == "1" ]]; then
  batches=(${BATCHES:-1 2 4})
  lengths=(${LENGTHS:-1024 2048 8192 16384 32768})
  for batch in "${batches[@]}"; do
    for len in "${lengths[@]}"; do
      run_cell "$batch" "$len" 0 || true
      run_cell "$batch" "$len" 1 || true
    done
  done
else
  run_cell "${BATCH:-1}" "${LEN:-1024}" "${NSYS:-0}"
fi
stop_server
echo "summary: $SUMMARY"
