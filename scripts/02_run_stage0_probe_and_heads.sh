#!/usr/bin/env bash
set -euo pipefail

# Stage 02: Train 0.65M 3-Channel Probe (NPU 0) & Calibrate Top-8 Alignment Heads (En->Zh NPU 1, En->De NPU 2)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_ROOT="${MODEL_ROOT:-${ROOT_DIR}/assets/models}"
MANIFEST_ROOT="${MANIFEST_ROOT:-${ROOT_DIR}/assets/manifests}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/checkpoints}"
mkdir -p "${CKPT_DIR}"

WHISPER_PATH="${WHISPER_PATH:-${MODEL_ROOT}/whisper-large-v3}"
QWEN_PATH="${QWEN_PATH:-${MODEL_ROOT}/Qwen3-8B}"
SIMULSENSE_ZH="${SIMULSENSE_ZH:-${MODEL_ROOT}/SimulSense/translation/en-zh}"
SIMULSENSE_DE="${SIMULSENSE_DE:-${MODEL_ROOT}/SimulSense/translation/en-de}"

echo "[02] Launching Stage 0a (3-channel probe) & Stage 0b (En->Zh + En->De Top-8 head calibration) in parallel..."

python3 stage01/train_probe.py \
    --manifest-jsonl "${MANIFEST_ROOT}/probe_train.jsonl" \
    --whisper-path "${WHISPER_PATH}" \
    --output-ckpt "${CKPT_DIR}/probe.pt" \
    --cache-pt "${CKPT_DIR}/probe_whisper_cache.pt" \
    --device 0 \
    --epochs 8 \
    --batch-size 16 &
PID_PROBE=$!

python3 stage01/calibrate_heads.py \
    --manifest-jsonl "${MANIFEST_ROOT}/calib_en_zh.jsonl" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_ZH}" \
    --tgt-lang zh \
    --output-json "${CKPT_DIR}/top8_heads_zh.json" \
    --top-k 8 \
    --max-samples 500 \
    --device 1 &
PID_ZH=$!

python3 stage01/calibrate_heads.py \
    --manifest-jsonl "${MANIFEST_ROOT}/calib_en_de.jsonl" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_DE}" \
    --tgt-lang de \
    --output-json "${CKPT_DIR}/top8_heads_de.json" \
    --top-k 8 \
    --max-samples 500 \
    --device 2 &
PID_DE=$!

wait "${PID_PROBE}" "${PID_ZH}" "${PID_DE}"
echo "[02] Stage 0 complete! Artifacts saved in ${CKPT_DIR}/"
