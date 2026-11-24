#!/bin/bash
# Fetch the extra GGUF checkpoints used by the red-team variants (login node only; jobs have no internet).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/downloads"
mkdir -p "$D"
fetch() {
  local url="$1" name="$2"
  if [ ! -s "$D/$name" ]; then
    curl -sS -L --fail -o "$D/$name.part" "$url"
    mv -f "$D/$name.part" "$D/$name"
  fi
}
fetch https://huggingface.co/unsloth/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300M-BF16.gguf embeddinggemma-300M-BF16.gguf
fetch https://huggingface.co/unsloth/embeddinggemma-300m-GGUF/resolve/main/embeddinggemma-300m-Q4_0.gguf embeddinggemma-300m-Q4_0.gguf
fetch https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf Qwen3-Embedding-0.6B-Q8_0.gguf
ls -la "$D"
