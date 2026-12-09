#!/usr/bin/env bash
# Full attention decode sweep, matched to the non-nsys ZoomKV run.
# Qwen3-4B, TP=2. Input lengths 1k/2k/8k/16k/32k. Output length 768.
# Batch 1, 2, 4. One prompt per prefill forward. No nsys.
#
#   OUT_LEN=768 RUN_ALL=1 bash /root/zoomkv_sglang/scripts/decode_fullattn_4b_tp2.sh
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
TP=2
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e/decode_fullattn_out768}
SUMMARY="$OUT_DIR/summary.tsv"
SERVER_PID=""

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

stop_server() {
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
  local out_len="${OUT_LEN:-768}"
  local tag="b${batch}_l${len}_nsys0"
  local log="$OUT_DIR/${tag}.log"
  local jsonl="$OUT_DIR/${tag}.jsonl"
  local context=$((len + len + 256))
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

  # An empty SGLANG_PLUGINS means "load every installed plugin".
  # A name that is not sglang_zoomkv keeps the ZoomKV entry point out.
  local -a cmd=(
    env
    SGLANG_PLUGINS=none
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="$allow_long"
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
  if grep -q "\[ZoomKV\]" "$log"; then
    echo "FAIL ${tag}: ZoomKV is loaded, this run must be full attention"
    echo "Stop. Full attention did not stay free of the ZoomKV plugin."
    stop_server
    exit 1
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

  python - "$jsonl" "$tag" "$batch" "$len" "$SUMMARY" << 'PY'
import json, sys
path, tag, batch, length, summary = sys.argv[1:]
row = json.loads(open(path).readline())
tpot = float(row["mean_tpot_ms"])
decode = 1000.0 / tpot if tpot else 0.0
out = float(row.get("output_throughput", 0.0))
lat = float(row.get("duration", 0.0))
with open(summary, "a") as fh:
    fh.write(
        f"{tag}\t{batch}\t{length}\t0\t{lat:.3f}\t{tpot:.3f}\t{decode:.2f}\t{out:.3f}\t{path}\n"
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
      run_cell "$batch" "$len" || true
    done
  done
else
  run_cell "${BATCH:-1}" "${LEN:-1024}"
fi
stop_server
echo "summary: $SUMMARY"
