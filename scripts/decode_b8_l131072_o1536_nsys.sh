#!/usr/bin/env bash
# ZoomKV offload, batch 8, input 131072, output 1536, nsys.
# Host cgroup limit is 180 GiB. Batch 4 measured 96.8 GiB after the int4 KV
# and Quest index allocation; batch 8 stays near 170 GiB. Batch 9 exceeds it.
# Decode builds a retrieval chunk every 512 new tokens, so 1536 covers three.
set -u
export NSYS=1
export BATCHES=8
export LENGTHS=131072
export OUT_LEN=1536
export OUT_DIR=/root/zoomkv_e2e/decode_b8_l131072_o1536_nsys
exec bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
