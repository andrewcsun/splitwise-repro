#!/usr/bin/env bash
# Usage:
#   ./run_all.sh smoke                 # ~3-5 min harness check with a 0.5B model
#   ./run_all.sh full                  # all configs (~1 h on H100 after weights are cached)
#   ./run_all.sh llama31_bf16 ...      # just the named configs
# Env:
#   TAG=h100        results go to results/$TAG (default: derived from the GPU name)
#   CUDA_VISIBLE_DEVICES=0             pick the GPU (one GPU only)
#   GPU_MEM_UTIL=0.9                   fraction of GPU memory vLLM may use
#   MODEL_DIR=/path                    optional dir holding local copies, e.g. $MODEL_DIR/Llama-3.1-8B-Instruct
set -uo pipefail
cd "$(dirname "$0")"

MODE="${1:-full}"
if [[ "$MODE" == "smoke" ]]; then
  CONFIGS="smoke"
elif [[ "$MODE" == "full" ]]; then
  CONFIGS="llama31_bf16 llama2_bf16 llama31_fp8kv llama31_fp8"
else
  CONFIGS="$*"
fi

if [[ -z "${TAG:-}" ]]; then
  NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}" 2>/dev/null | head -1)
  TAG=$(echo "$NAME" | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia //; s/[^a-z0-9]+/-/g; s/-+$//')
  TAG="${TAG:-unknown}"
  [[ "$MODE" == "smoke" ]] && TAG="smoke-$TAG"
fi
OUT="results/$TAG"
mkdir -p "$OUT/logs"
echo "== results -> $OUT ; configs: $CONFIGS"

python -m bench.env_info --out "$OUT" > /dev/null

STATUS=0
for c in $CONFIGS; do
  echo "== $(date +%H:%M:%S) config $c"
  python -m bench.run_config --config "$c" --out "$OUT" ${DRY_RUN:+--dry-run --phases prefill,decode} 2>&1 | tee -a "$OUT/logs/$c.log"
  rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then
    echo "!! config $c exited with $rc (see $OUT/logs/$c.log); continuing" | tee -a "$OUT/logs/FAILURES.txt"
    STATUS=1
  fi
done

ZIP="results_${TAG}.zip"
rm -f "$ZIP"
(zip -qr "$ZIP" "$OUT" 2>/dev/null || python -c "import shutil,sys; shutil.make_archive(sys.argv[1][:-4],'zip','.',sys.argv[2])" "$ZIP" "$OUT")
echo "== done. Email back: $(pwd)/$ZIP ($(du -h "$ZIP" | cut -f1))"
exit $STATUS
