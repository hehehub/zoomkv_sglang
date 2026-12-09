#!/usr/bin/env bash
# One full-attention prefill on Qwen3-4B, TP=2.
# Dense FlashInfer for both prefill and decode. Offload is off, sparse is off,
# and chunked prefill is off, so each 131072-token request is one dense forward.
# Requests run one at a time, matching the bs=1 rows in the four-mode table.
set -u

ROOT=/root/zoomkv_sglang
MODEL=${MODEL:-$ROOT/models/Qwen3-4B}
PORT=${PORT:-33041}
INPUT_LEN=${INPUT_LEN:-131072}
OUTPUT_LEN=${OUTPUT_LEN:-32}
BATCH=${BATCH:-2}
TP=2
OUT_DIR=${OUT_DIR:-/root/zoomkv_e2e}
LOG="$OUT_DIR/prefill_fullattn.log"
JSONL="$OUT_DIR/prefill_fullattn.jsonl"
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

context=$((INPUT_LEN + OUTPUT_LEN + 256))
max_tokens=$((INPUT_LEN * BATCH + OUTPUT_LEN * BATCH + 4096))
yarn=()
allow_long=0
if (( context > 40960 )); then
  allow_long=1
  yarn=(--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":40960}}')
fi

echo "full attention  model=$MODEL tp=$TP requests=$BATCH input=$INPUT_LEN offload=false chunked_prefill=off"
stop_server
: >"$LOG"

env \
  SGLANG_PLUGINS=sglang_zoomkv \
  SGLANG_ZOOMKV_OFFLOAD=false \
  SGLANG_ZOOMKV_PREFILL_ALL_FIRST=0 \
  SGLANG_ZOOMKV_PREFILL_MODE=fullattn \
  SGLANG_ZOOMKV_PREFILL_OVERLAP=0 \
  SGLANG_ZOOMKV_PREFILL_DENSE_LAYERS=999 \
  SGLANG_ZOOMKV_BREAK_DECODE_GRAPH=0 \
  SGLANG_ZOOMKV_MAX_NEW_TOKENS="$OUTPUT_LEN" \
  SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="$allow_long" \
  python -m sglang.launch_server \
    --model-path "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 \
    --context-length "$context" \
    --max-total-tokens "$max_tokens" \
    --mem-fraction-static 0.75 \
    --prefill-attention-backend flashinfer \
    --decode-attention-backend flashinfer \
    --cuda-graph-backend-decode full \
    --cuda-graph-max-bs-decode 1 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-prefill-tokens "$INPUT_LEN" \
    --max-running-requests 1 \
    --tp-size "$TP" \
    --page-size 1 \
    --disable-custom-all-reduce \
    "${yarn[@]}" \
    >>"$LOG" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 900); do
  if grep -q "The server is fired up and ready to roll" "$LOG"; then
    ready=1
    break
  fi
  if grep -qE "CUDA out of memory|Scheduler hit an exception" "$LOG"; then
    echo "FAIL fullattn: server error, see $LOG"
    tail -n 30 "$LOG"
    exit 1
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "FAIL fullattn: server exited, see $LOG"
    tail -n 30 "$LOG"
    exit 1
  fi
  sleep 2
done
if [[ "$ready" != "1" ]]; then
  echo "FAIL fullattn: server not ready, see $LOG"
  tail -n 30 "$LOG"
  exit 1
fi

python -m sglang.benchmark.serving \
  --backend sglang --host 127.0.0.1 --port "$PORT" \
  --dataset-name random-ids --tokenize-prompt \
  --random-range-ratio 1.0 --seed 42 \
  --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
  --num-prompts "$BATCH" --max-concurrency 1 \
  --warmup-requests 0 \
  --tag prefill_fullattn \
  --output-file "$JSONL"
client=$?
if [[ "$client" != "0" ]]; then
  echo "FAIL fullattn: client exit ${client}, see $LOG"
  exit 1
fi

python3 - <<PY
import re
from pathlib import Path
text = Path("$LOG").read_text(errors="replace")
pat = re.compile(
    r"prefill_time mode=(\S+) rank=(-?\d+) seq=(-?\d+) bs=(\d+) "
    r"overlap=(\d) sparse=(\d+) forward_ms=([0-9.]+) "
    r"offload_ms=([0-9.]+) total_ms=([0-9.]+)"
)
rows = []
for m in pat.finditer(text):
    if int(m.group(3)) != $INPUT_LEN:
        continue
    rows.append((int(m.group(2)), float(m.group(9)), float(m.group(7)), float(m.group(8)), int(m.group(4))))
print()
print("full attention  input=$INPUT_LEN  每条请求单独 prefill  bs=1  offload=关  chunk=关")
print("第几条 | 卡 | bs | total_ms | forward_ms | offload_ms")
if not rows:
    print("FAIL: 日志里没有 131072 的 prefill_time")
    raise SystemExit(1)
for i, (rank, total, fwd, off, bs) in enumerate(rows, 1):
    print(f"{i} | {rank} | {bs} | {total:.1f} | {fwd:.1f} | {off:.1f}")
print("和四组表对比时看每条的 total_ms。第2条是稳定耗时。")
print("log=$LOG")
PY
