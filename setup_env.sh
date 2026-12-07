#!/usr/bin/env bash
# Creates .venv with vLLM + NVML bindings. Run once per machine.
#   ./setup_env.sh            # latest vLLM
#   VLLM_VERSION=0.x.y ./setup_env.sh   # pin a version (e.g. if the driver is too old for the latest)
set -euo pipefail
cd "$(dirname "$0")"
SPEC="vllm${VLLM_VERSION:+==$VLLM_VERSION}"

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install "$SPEC" nvidia-ml-py numpy
else
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -U pip
  pip install "$SPEC" nvidia-ml-py numpy
fi

python - <<'EOF'
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| GPU visible:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
echo "OK. Now: source .venv/bin/activate"
