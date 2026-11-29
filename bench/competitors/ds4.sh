#!/usr/bin/env bash
# Scenario 3 for ds4: DeepSeek-V4-Flash, larger than RAM.
# Run it from a ds4 checkout. download_model.sh gets the ds4f-q2 file (about 81 GiB).
# The lowest RAM size that ds4 documents is 64 GB, so a failure on 24 GB is a valid result.
# This script is not run on any machine yet.
set -euo pipefail

./download_model.sh ds4f-q2
./ds4-bench -m ds4flash.gguf --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 8192 --step-incr 2048 --gen-tokens 128
