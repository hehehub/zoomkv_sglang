#!/usr/bin/env bash
# Full attention then ZoomKV offload. No nsys.
# Input 16384, 32768, 65536, 131072. Output 2048. Batch 1 then 2.
# Custom all-reduce stays on. summary.tsv decode_tok_s is 1000/mean_tpot, per request.
set -u
export NSYS=0
export SKIP_FULLATTN=0
export BATCHES="1 2"
export LENGTHS="16384 32768 65536 131072"
export OUT_LEN=2048
export OUT_DIR=/root/zoomkv_e2e/decode_b1b2_l16to128k_o2048
exec bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
