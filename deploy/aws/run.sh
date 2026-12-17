#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MODEL_ROOT:?set MODEL_ROOT}"
[[ "$MODEL_ROOT" == /* && -d "$MODEL_ROOT/text/ax31" ]] || exit 2
base="$MODEL_ROOT/baseline"
lab="$MODEL_ROOT/lab"
py="$lab/.venv/bin/python"
ax="$MODEL_ROOT/text/.venv/bin/python"
probe="$base/runs/20261020_cure_probe_sd21_2048/encoder_detector.pt"
tgif="$base/runs/tgif_fused_common_evaluation/tgif-epoch20.pth"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export AI_TEXT_BASE_DIR="$MODEL_ROOT/text/ax31/runtime/ax-base" AI_TEXT_DEVICE=cpu
export AI_TEXT_ADAPTER_PATH="$MODEL_ROOT/text/ax31/assets/epoch-31.safetensors"
export AI_TEXT_PACKAGE_ROOT="$PWD/text-ai/ax31"
export PYTHONPATH="$PWD/src"
export DUNDEUNI_CURE_ROOT="$base" DUNDEUNI_TRUFOR_ROOT="$base" DUNDEUNI_TRUFOR_ARCHIVE=1
export DUNDEUNI_RECHECK_ASSETS="$lab" DUNDEUNI_RECHECK_PYTHON="$py"
export FORENSICS_MASKCLIP_REGISTRY="$lab/IMDLBenCo" FORENSICS_FUSED_SOURCE="$base"
export DUNDEUNI_MASKCLIP_CUDA="${DUNDEUNI_MASKCLIP_CUDA:-0}"
export DUNDEUNI_QA_TEXT_ROUTES=1 DUNDEUNI_PRELOAD=1 DUNDEUNI_RECHECK=1 DUNDEUNI_RECHECK_EVALUATION=1
export DUNDEUNI_RECHECK_POLICY="$PWD/docs/screen-qa-v3.json"
export DUNDEUNI_RECHECK_POLICY_SHA256=7f12816863911d0266267fc17e98dc2ad0bde57ecdbb44fdbfc6e5a379753b03
if [[ ${1:-} == check ]]; then
  PYTHONPATH="$AI_TEXT_PACKAGE_ROOT/src" "$ax" -c 'from ax_text.artifacts import verify_assets; from ax_text.settings import Settings; verify_assets(Settings.from_env()); print("A.X OK")'
  exec "$py" deploy/aws/preflight.py "$probe" "$tgif"
fi
[[ ${AI_SERVICE_TOKEN:-} =~ ^[^[:space:]]{32,}$ ]] || { echo "Check AI_SERVICE_TOKEN" >&2; exit 2; }
case "${1:-}" in
  text) export PYTHONPATH="$AI_TEXT_PACKAGE_ROOT/src"
        exec "$ax" -m ax_text --host 127.0.0.1 --port 8767 ;;
  image) export DUNDEUNI_AI_SERVICE_TOKEN="$AI_SERVICE_TOKEN"
         unset AI_SERVICE_TOKEN
         exec "$py" -m image_analysis --mode cure-stride --port 8765 --probe-cure-checkpoint "$probe" --fused-weights "$base/weights/FUSED" --stride-tgif "$tgif" --stride-head "$base/training-weighted-mask.pt" ;;
  smoke) shift; exec "$py" deploy/aws/smoke.py "$@" ;;
  *) echo "Usage: bash deploy/aws/run.sh check|text|image|smoke" >&2; exit 2 ;;
esac
