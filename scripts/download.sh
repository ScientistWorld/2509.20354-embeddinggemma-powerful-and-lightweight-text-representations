#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.33 GB
# Estimated disk usage after extraction: 0.33 GB
#
# This script downloads to workspace-local paths so a future user with
# just the repository can fetch everything needed for offline jobs.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/stsbenchmark-sts data/downloads/sickr-sts data/downloads/embeddinggemma-300M-GGUF

if [ ! -e data/downloads/stsbenchmark-sts/test.jsonl.gz ]; then
  curl -L --fail \
    -o data/downloads/stsbenchmark-sts/test.jsonl.gz \
    https://huggingface.co/datasets/mteb/stsbenchmark-sts/resolve/main/test.jsonl.gz
fi

if [ ! -e data/downloads/sickr-sts/test.jsonl.gz ]; then
  curl -L --fail \
    -o data/downloads/sickr-sts/test.jsonl.gz \
    https://huggingface.co/datasets/mteb/sickr-sts/resolve/main/test.jsonl.gz
fi

if [ ! -e data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf ]; then
  curl -L --fail \
    -o data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf \
    https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf
fi
