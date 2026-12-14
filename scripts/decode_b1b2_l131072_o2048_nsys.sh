#!/usr/bin/env bash
# ZoomKV offload, nsys. Input 131072, output 2048, batch 1 and 2.
# Decode topk is recomputed for every token inside the CUDA graph.
# One server per batch. cuda-graph-trace stays node.
set -u
export NSYS=1
export SKIP_FULLATTN=1
export BATCHES="1 2"
export LENGTHS=131072
export OUT_LEN=2048
export OUT_DIR=/root/zoomkv_e2e/decode_b1b2_l131072_o2048_nsys
exec bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
