#!/usr/bin/env bash
# Pre-download weights (safetensors only, ~31 GB total) so benchmark runs never wait on the network.
# Needs `hf auth login` (or HF_TOKEN set) with access to the gated Llama repos.
# Set HF_HOME to a disk with space if your home directory is small.
set -euo pipefail
source "$(dirname "$0")/.venv/bin/activate"
for m in meta-llama/Llama-3.1-8B-Instruct meta-llama/Llama-2-7b-hf Qwen/Qwen2.5-0.5B-Instruct; do
  echo "== $m"
  hf download "$m" --include "*.safetensors" "*.json" "tokenizer*" "*.model" \
    || huggingface-cli download "$m" --include "*.safetensors" "*.json" "tokenizer*" "*.model"
done
