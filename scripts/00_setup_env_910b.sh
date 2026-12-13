#!/usr/bin/env bash
set -euo pipefail

# Stage 00: Verify Ascend 910B environment and install lightweight Python dependencies
# NEVER overwrites preinstalled torch / torch_npu!

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "[00] Checking Python & Ascend 910B (torch_npu) availability..."
python3 - <<'PY'
import torch
print("PyTorch version:", torch.__version__)
try:
    import torch_npu
    print("torch_npu version:", getattr(torch_npu, "__version__", "installed"))
    print("NPU available:", torch.npu.is_available(), "| count:", torch.npu.device_count())
except Exception as e:
    print("torch_npu not found (running on CUDA/CPU?):", e)
    print("CUDA available:", torch.cuda.is_available())
PY

echo "[00] Installing lightweight dependencies (preserving preinstalled torch/torch_npu)..."
python3 -m pip install --no-deps --upgrade-strategy only-if-needed -r requirements_910b.txt || \
python3 -m pip install -r requirements_910b.txt

if [ -d "${ROOT_DIR}/third_party/OmniSTEval" ]; then
    echo "[00] Installing bundled OmniSTEval (editable, --no-deps)..."
    python3 -m pip install --no-deps -e "${ROOT_DIR}/third_party/OmniSTEval"
fi

echo "[00] Running local unit & E2E smoke tests..."
python3 -m pytest tests/ -v

echo "[00] Environment ready!"
