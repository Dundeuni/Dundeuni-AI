#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MODEL_ROOT:?set MODEL_ROOT}"
[[ "$MODEL_ROOT" == /* && -d "$MODEL_ROOT/text/ax31" ]] || exit 2
nvidia-smi
venv() {
  "$1" -m venv "$MODEL_ROOT/$2"
  py="$MODEL_ROOT/$2/bin/python"
  "$py" -m pip install --upgrade pip
}
pip_install() { "$py" -m pip install "$@"; }
gpu_check() {
  "$py" -m pip check
  "$py" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.ones(1,device="cuda").item())'
}
venv python3.11 lab/.venv
pip_install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip_install -r requirements.txt -r recheck_runtime/requirements.txt albumentations==2.0.8 appdirs==1.4.4
gpu_check
venv python3.12 baseline/.venv/cure
pip_install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip_install numpy==1.26.4 albumentations==2.0.8 opencv-python-headless==4.10.0.84 timm==0.9.16 Pillow==11.3.0
gpu_check
venv python3.9 baseline/.venv/trufor
pip_install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip_install numpy==1.23.5 timm==0.5.4 yacs matplotlib tqdm opencv-python-headless==4.10.0.84
gpu_check
venv python3.12 text/.venv
pip_install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip_install -r text-ai/ax31/requirements.txt
"$py" -m pip check
bash deploy/aws/run.sh check
