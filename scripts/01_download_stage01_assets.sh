#!/usr/bin/env bash
set -euo pipefail

# Stage 01: Download verified HuggingFace models for Stage 0 & Stage 1 (En->Zh & En->De)
# Override MODEL_ROOT or HF_ENDPOINT (e.g. https://hf-mirror.com) as needed on your cluster.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_ROOT="${MODEL_ROOT:-${ROOT_DIR}/assets/models}"
mkdir -p "${MODEL_ROOT}"

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

echo "[01] Downloading models into ${MODEL_ROOT}..."
python3 - "${MODEL_ROOT}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(sys.argv[1])
targets = [
    ("openai/whisper-large-v3", root / "whisper-large-v3", None),
    ("Qwen/Qwen3-8B", root / "Qwen3-8B", None),
    ("tan-ht/SimulSense", root / "SimulSense", ["translation/en-zh/*", "translation/en-de/*"]),
]

for repo_id, local_dir, allow_patterns in targets:
    print(f"Downloading {repo_id} -> {local_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        resume_download=True,
    )
print("[01] All Stage 0/1 backbone weights downloaded successfully!")
PY

echo ""
echo "[01] Next step: prepare your word-aligned JSONL manifests under ${ROOT_DIR}/assets/manifests/:"
echo "  - probe_train.jsonl: each line {\"wav_path\": \"...\", \"words\": [{\"word\": \"...\", \"start\": 0.1, \"end\": 0.4}, ...]}"
echo "  - calib_en_zh.jsonl / calib_en_de.jsonl: each line {\"wav_path\": \"...\", \"target_text\": \"...\", \"words\": [...]}"
echo "  - test_en_zh.jsonl / test_en_de.jsonl: each line {\"id\": \"...\", \"wav_path\": \"...\", \"source_text\": \"...\", \"target_text\": \"...\", \"words\": [...]}"
