#!/usr/bin/env bash
# 16k, 32k, 64k, 128k. Batch 1 then 2. Output 2048.
# Full attention and ZoomKV, first without nsys, then the same cells under nsys.
set -u
bash /root/zoomkv_sglang/scripts/decode_b1b2_l16to128k_o2048.sh
bash /root/zoomkv_sglang/scripts/decode_b1b2_l16to128k_o2048_nsys.sh
