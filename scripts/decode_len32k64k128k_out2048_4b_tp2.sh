#!/usr/bin/env bash
# Qwen3-4B, TP=2, no nsys.
# Batch 1, 2, 4. Input 32768, 65536, 131072. Output 2048.
# Each cell runs full attention, then ZoomKV offload with dense prefill.
# Full attention at batch 4 is skipped. ZoomKV still runs at batch 4.
#
#   bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
#   NSYS=1 bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
#
# ZoomKV offload returns retrieval pages, so its pool only has to hold one
# full prefill.
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
TP=2
OUT_LEN=${OUT_LEN:-2048}
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e/decode_len32k64k128k_out2048}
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
  printf "tag\tmode\tbatch\tinput_len\toutput_len\tnsys\tprefill_ttft_ms\tmedian_ttft_ms\tp99_ttft_ms\ttpot_ms\tdecode_tok_s\tlatency_s\tjsonl\n" >"$SUMMARY"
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
  for _ in $(seq 1 1200); do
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

record_row() {
  local jsonl="$1"
  local tag="$2"
  local mode="$3"
  local batch="$4"
  local length="$5"
  local out_len="$6"
  local nsys="${7:-0}"
  python - "$jsonl" "$tag" "$mode" "$batch" "$length" "$out_len" "$nsys" "$SUMMARY" << 'PY'
import json, sys
path, tag, mode, batch, length, out_len, nsys, summary = sys.argv[1:]
row = json.loads(open(path).read().splitlines()[-1])
ttft = float(row["mean_ttft_ms"])
median = float(row.get("median_ttft_ms", ttft))
p99 = float(row.get("p99_ttft_ms", ttft))
tpot = float(row["mean_tpot_ms"])
decode = 1000.0 / tpot if tpot else 0.0
lat = float(row.get("duration", 0.0))
with open(summary, "a") as fh:
    fh.write(
        f"{tag}\t{mode}\t{batch}\t{length}\t{out_len}\t{nsys}\t"
        f"{ttft:.1f}\t{median:.1f}\t{p99:.1f}\t{tpot:.3f}\t{decode:.2f}\t{lat:.3f}\t{path}\n"
    )
print(
    f"OK {tag}  prefill_ttft={ttft/1000:.2f}s  "
    f"tpot={tpot:.2f}ms  decode={decode:.1f} tok/s  latency={lat:.1f}s"
)
PY
}

run_client() {
  local tag="$1"
  local jsonl="$2"
  local length="$3"
  local out_len="$4"
  local batch="$5"
  local rounds="${ROUNDS:-1}"
  local prompts=$((batch * rounds))
  python -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port "$PORT" \
    --dataset-name random-ids --tokenize-prompt \
    --random-range-ratio 1.0 --seed 42 \
    --random-input-len "$length" --random-output-len "$out_len" \
    --num-prompts "$prompts" --max-concurrency "$batch" \
    --warmup-requests 0 \
    --tag "$tag" \
    --output-file "$jsonl"
}

launch_server() {
  local log="$1"
  shift
  "$@" >>"$log" 2>&1 &
  SERVER_PID=$!
  if ! wait_ready "$log"; then
    echo "FAIL server did not start, see $log"
    tail -n 20 "$log"
    return 1
  fi
}

yarn_args() {
  local context="$1"
  YARN=()
  ALLOW_LONG=0
  if (( context > 40960 )); then
    ALLOW_LONG=1
    YARN=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":40960}}')
  fi
}

run_fullattn() {
  local batch="$1"
  local length="$2"
  local out_len="$3"
  local nsys="${4:-0}"
  local tag="fullattn_b${batch}_l${length}_o${out_len}"
  if [[ "$nsys" == "1" ]]; then
    tag="${tag}_nsys1"
  fi
  local log="$OUT_DIR/${tag}.log"
  local jsonl="$OUT_DIR/${tag}.jsonl"
  local context=$((length + out_len + 256))
  local max_tokens=$((batch * (length + out_len) + 8192))
  yarn_args "$context"

  echo "======== ${tag} ========"
  stop_server
  : >"$log"
  local -a cmd=(
    env
    SGLANG_PLUGINS=none
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="$ALLOW_LONG"
  )
  if [[ "$nsys" == "1" ]]; then
    if ! command -v nsys >/dev/null 2>&1; then
      echo "FAIL ${tag}: nsys not found"
      return 1
    fi
    NSYS_SESSION="full_${tag}"
    NSYS_REPORT_BASE="$OUT_DIR/${tag}"
    cmd+=(
      nsys launch "--session-new=$NSYS_SESSION"
      --trace=cuda,nvtx
      --cuda-graph-trace=node
      --trace-fork-before-exec=true
      env "LD_PRELOAD=/root/zoomkv_sglang/scripts/libcupti_host_pinned.so${LD_PRELOAD:+:$LD_PRELOAD}"
    )
  fi
  cmd+=(
    python -m sglang.launch_server
    --model-path "$MODEL"
    --host 127.0.0.1 --port "$PORT"
    --dtype bfloat16
    --context-length "$context"
    --max-total-tokens "$max_tokens"
    --mem-fraction-static 0.75
    --prefill-attention-backend flashinfer
    --decode-attention-backend flashinfer
    --cuda-graph-backend-decode full
    --cuda-graph-max-bs-decode "$batch"
    --disable-radix-cache
    --chunked-prefill-size -1
    --max-prefill-tokens "$length"
    --max-running-requests "$batch"
    --tp-size "$TP"
    --page-size 1
  )
  if (( ${#YARN[@]} )); then
    cmd+=("${YARN[@]}")
  fi
  launch_server "$log" "${cmd[@]}" || return 1
  if grep -q "\[ZoomKV\]" "$log"; then
    echo "FAIL ${tag}: ZoomKV is loaded"
    return 1
  fi
  if [[ "$nsys" == "1" ]]; then
    nsys start --session "$NSYS_SESSION" --sample=none --cpuctxsw=none \
      --force-overwrite=true -o "$OUT_DIR/${tag}" >>"$log" 2>&1 || true
  fi
  run_client "$tag" "$jsonl" "$length" "$out_len" "$batch" || return 1
  record_row "$jsonl" "$tag" fullattn "$batch" "$length" "$out_len" "$nsys"
}

run_zoomkv() {
  local batch="$1"
  local length="$2"
  local out_len="$3"
  local nsys="${4:-0}"
  local tag="zoomkv_offload_b${batch}_l${length}_o${out_len}"
  if [[ "$nsys" == "1" ]]; then
    tag="${tag}_nsys1"
  fi
  local log="$OUT_DIR/${tag}.log"
  local jsonl="$OUT_DIR/${tag}.jsonl"
  local context=$((length + out_len + 256))
  local full_pool=$((batch * (length + out_len) + 8192))
  local max_tokens="$full_pool"
  # Two 128k sequences fit. Four do not. Offload only needs one full prefill.
  if (( full_pool > 300000 )); then
    max_tokens=$((length + batch * out_len + 16384))
  fi
  yarn_args "$context"

  echo "======== ${tag} ========"
  stop_server
  : >"$log"
  local -a cmd=(
    env
    SGLANG_PLUGINS=sglang_zoomkv
    SGLANG_ZOOMKV_OFFLOAD=true
    SGLANG_ZOOMKV_DENSE_PREFILL=1
    SGLANG_ZOOMKV_SERIAL_PREFILL=1
    SGLANG_ZOOMKV_PREFILL_COHORT="$batch"
    SGLANG_ZOOMKV_FINAL_TOPK=100
    SGLANG_ZOOMKV_MAX_NEW_TOKENS="$out_len"
    SGLANG_ZOOMKV_FULL_ATTENTION_THRESHOLD=0
    SGLANG_ZOOMKV_FALLBACK_BACKEND=flashinfer
    POLAR_QUEST_CHUNK=16
    POLAR_QUEST_LARGE_RATIO=0.4
    POLAR_CDS_DENSE_RATIO=0.15
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="$ALLOW_LONG"
  )
  if [[ "$nsys" == "1" ]]; then
    if ! command -v nsys >/dev/null 2>&1; then
      echo "FAIL ${tag}: nsys not found"
      return 1
    fi
    NSYS_SESSION="zoom_${tag}"
    NSYS_REPORT_BASE="$OUT_DIR/${tag}"
    cmd+=(SGLANG_ZOOMKV_NVTX_HOST=1)
    cmd+=(
      nsys launch "--session-new=$NSYS_SESSION"
      --trace=cuda,nvtx
      --cuda-graph-trace=node
      --trace-fork-before-exec=true
      env "LD_PRELOAD=/root/zoomkv_sglang/scripts/libcupti_host_pinned.so${LD_PRELOAD:+:$LD_PRELOAD}"
    )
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
    --max-prefill-tokens "$length"
    --max-running-requests "$batch"
    --tp-size "$TP"
    --page-size 1
  )
  if (( ${#YARN[@]} )); then
    cmd+=("${YARN[@]}")
  fi
  launch_server "$log" "${cmd[@]}" || return 1
  if [[ "$nsys" == "1" ]]; then
    nsys start --session "$NSYS_SESSION" --sample=none --cpuctxsw=none \
      --force-overwrite=true -o "$OUT_DIR/${tag}" >>"$log" 2>&1 || true
  fi
  run_client "$tag" "$jsonl" "$length" "$out_len" "$batch" || return 1
  if ! grep -q "prefill attention is dense FlashInfer" "$log"; then
    echo "FAIL ${tag}: dense prefill switch did not announce, see $log"
    return 1
  fi
  if [[ "$nsys" == "1" ]] && ! grep -q "decode NVTX host ranges enabled" "$log"; then
    echo "FAIL ${tag}: decode NVTX host ranges did not load, see $log"
    return 1
  fi
  if grep -q "capture failed" "$log"; then
    echo "WARN ${tag}: decode CUDA graph was not captured"
  fi
  record_row "$jsonl" "$tag" zoomkv_offload "$batch" "$length" "$out_len" "$nsys"
}

trap 'stop_server; exit 130' INT TERM

batches=(${BATCHES:-1 2 4})
lengths=(${LENGTHS:-32768 65536 131072})
echo "output=${OUT_LEN} batches=${batches[*]} lengths=${lengths[*]} rounds=${ROUNDS:-1} nsys=${NSYS:-0}"
for batch in "${batches[@]}"; do
  for len in "${lengths[@]}"; do
    if [[ "${NSYS:-0}" == "1" ]]; then
      if [[ "${SKIP_FULLATTN:-0}" != "1" ]] && (( batch < 4 )); then
        run_fullattn "$batch" "$len" "$OUT_LEN" 1 || echo "FAIL fullattn nsys b${batch} l${len}"
      fi
      run_zoomkv "$batch" "$len" "$OUT_LEN" 1 || echo "FAIL zoomkv nsys b${batch} l${len}"
      continue
    fi
    if [[ "${SKIP_FULLATTN:-0}" == "1" ]]; then
      run_zoomkv "$batch" "$len" "$OUT_LEN" || echo "FAIL zoomkv b${batch} l${len}"
      continue
    fi
    if (( batch >= 4 )); then
      echo "SKIP fullattn b${batch} l${len}"
    else
      run_fullattn "$batch" "$len" "$OUT_LEN" || echo "FAIL fullattn b${batch} l${len}"
    fi
    run_zoomkv "$batch" "$len" "$OUT_LEN" || echo "FAIL zoomkv b${batch} l${len}"
  done
done
stop_server
echo "summary: $SUMMARY"
