#!/bin/bash
# Download everything the environment needs that is too large for git.
#
# Run on a node with internet access BEFORE submitting compute jobs. Idempotent: skips files
# that already exist. The task data (visible slices) is committed under data/; the hidden test
# data is committed under eval/test/data/. Only the model weights are fetched here.
#
# Estimated total download size: 0.33 GB
# Estimated disk usage after extraction: 0.33 GB

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

fetch() {  # fetch <url> <dest>
  local url="$1" dest="$2"
  if [ ! -s "$dest" ]; then
    mkdir -p "$(dirname "$dest")"
    curl -L --fail -o "$dest.part" "$url"
    mv -f "$dest.part" "$dest"
  fi
}

# Released EmbeddingGemma-300M, Q8_0 GGUF conversion (includes the mean-pooling flag and the
# dense_2/dense_3 projection head), pinned to a revision.
fetch https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/0f741b5a6585bd53aeb15cd1372c56f2a0f65e12/embeddinggemma-300M-Q8_0.gguf \
  data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf
