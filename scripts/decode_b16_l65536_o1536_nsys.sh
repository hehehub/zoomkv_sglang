#!/usr/bin/env bash
# ZoomKV offload, batch 16, input 65536, output 1536, nsys.
# Host cgroup limit is 180 GiB. At input 131072, batch 4 measured 96.8 GiB
# and batch 8 stayed near 170 GiB; batch 9 exceeded the cgroup. The extra
# cost is about 18.3 GiB per 128k sequence, so a 64k sequence is about
# 9.2 GiB. Batch 16 lands near 170 GiB. Batch 17 is about 179 GiB.
# Decode builds a retrieval chunk every 512 new tokens, so 1536 covers three.
# Three waves share one server. Concurrency stays 16, so the host peak is
# still one wave; 48 prompts is 16 x 3.
set -u
export NSYS=1
export BATCHES=16
export LENGTHS=65536
export OUT_LEN=1536
export ROUNDS=3
export OUT_DIR=/root/zoomkv_e2e/decode_b16_l65536_o1536_nsys
exec bash /root/zoomkv_sglang/scripts/decode_len32k64k128k_out2048_4b_tp2.sh
