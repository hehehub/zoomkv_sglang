#!/usr/bin/env bash
# ZoomKV offload, batch 32, input 131072, output 1536, nsys.
# Decode builds a retrieval chunk every 512 new tokens, so 1536 covers
# three builds (at 512, 1024, and 1536) and then stops.
set -u
exec bash /root/zoomkv_sglang/scripts/decode_b8_l131072_o1536_nsys.sh
