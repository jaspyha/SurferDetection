#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Docker Desktop must be installed and running.
docker build --platform linux/amd64 -f Dockerfile.jshdr -t surfer-jshdr .
docker run --rm --platform linux/amd64 \
  -v "$(pwd):/workspace" \
  -w /workspace \
  surfer-jshdr \
  python glare/run_fu_jshdr.py \
    --input-dir data/surfer_labels_result/images \
    --output-dir results/fu_jshdr

