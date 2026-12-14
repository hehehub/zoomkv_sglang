#!/usr/bin/env bash
# ZoomKV offload only. Input 131072, output 2048, batch 1 then batch 2.
# First the speed run, then the same cells under nsys.
set -u
bash /root/zoomkv_sglang/scripts/decode_b1b2_l131072_o2048.sh
bash /root/zoomkv_sglang/scripts/decode_b1b2_l131072_o2048_nsys.sh
