#!/usr/bin/env bash
# ZoomKV offload, no nsys. Input 131072, output 2048, batch 1 and 2.
# Decode topk is recomputed for every token inside the CUDA graph.
# summary.tsv decode_tok_s is 1000/mean_tpot, per request.
# Host cgroup is 180 GiB. Batch 2 at 128k is far under the batch-8 limit.
set -u
export NSYS=0
export SKIP_FULLATTN=1
export BATCHES="1 2"
export LENGTHS=131072
export OUT_LEN=2048
export OUT_DIR=/root/zoomkv_e2e/decode_b1b2_l131072_o2048
exec bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
