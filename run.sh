#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 generate_dataset.py --count 200 --size 256
make
mkdir -p results
./batch_image --input input --output output --limit 200 | tee results/execution_log.txt
python3 verify_results.py
