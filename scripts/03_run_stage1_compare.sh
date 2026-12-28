#!/usr/bin/env bash
set -euo pipefail

# Stage 03: Controlled four-policy Stage 1 comparison (En->Zh & En->De).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_ROOT="${MODEL_ROOT:-${ROOT_DIR}/assets/models}"
MANIFEST_ROOT="${MANIFEST_ROOT:-${ROOT_DIR}/assets/manifests}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/checkpoints}"
ACOUSTIC_MODE="${ACOUSTIC_MODE:-balanced}"
if [[ "$ACOUSTIC_MODE" == legacy ]]; then
    OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/outputs/stage1}"
    CHUNK_MS="${CHUNK_MS:-1000}"
    PROBE_CKPT="${PROBE_CKPT:-${CKPT_DIR}/probe.pt}"
    acoustic_args=(--acoustic-mode legacy)
    wait_args=(--no-defer-empty --empty-wait-turns 0)
else
    EMPTY_WAIT_TURNS="${EMPTY_WAIT_TURNS:-4}"
    wait_args=(--empty-wait-turns "$EMPTY_WAIT_TURNS")
    OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/outputs/stage1_${ACOUSTIC_MODE}_wait${EMPTY_WAIT_TURNS}}"
    CHUNK_MS="${CHUNK_MS:-960}"
    if [[ -d /usr/local/Ascend && -d "${ROOT_DIR}/runs/acoustic_runner_20261227_r1/overlay" ]]; then
        ACOUSTIC_PYTHON="${ACOUSTIC_PYTHON:-${ROOT_DIR}/runs/acoustic_runner_20261227_r1/overlay}"
    fi
    if [[ -n "${ACOUSTIC_PYTHON:-}" ]]; then
        export PYTHONPATH="$ACOUSTIC_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export OMP_NUM_THREADS="${ACOUSTIC_THREADS:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    PROBE_CKPT="${PROBE_CKPT:-${ROOT_DIR}/runs/en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt}"
    acoustic_args=(--acoustic-mode "$ACOUSTIC_MODE")
    if [[ -n "${ACOUSTIC_MODEL_DIR:-}" ]]; then
        acoustic_args+=(--acoustic-model-dir "$ACOUSTIC_MODEL_DIR")
    fi
    [[ "$CHUNK_MS" == 960 && -f "$PROBE_CKPT" ]] || { echo "Expected 960 ms and frozen C2" >&2; exit 1; }
fi
COMET_MODEL="${COMET_MODEL:-Unbabel/XCOMET-XL}"

WHISPER_PATH="${WHISPER_PATH:-${MODEL_ROOT}/whisper-large-v3}"
QWEN_PATH="${QWEN_PATH:-${MODEL_ROOT}/Qwen3-8B}"
SIMULSENSE_ZH="${SIMULSENSE_ZH:-${MODEL_ROOT}/SimulSense/translation/en-zh}"
SIMULSENSE_DE="${SIMULSENSE_DE:-${MODEL_ROOT}/SimulSense/translation/en-de}"

mkdir -p "${OUT_ROOT}/en_zh" "${OUT_ROOT}/en_de"

wait_for_workers() {
    local worker_pid failed=0
    for worker_pid in "$@"; do
        if ! wait "${worker_pid}"; then
            echo "[03] Inference worker ${worker_pid} failed; refusing to continue." >&2
            failed=1
        fi
    done
    return "${failed}"
}

echo "[03] Step A: Running selective_retain & no_retain in parallel (En->Zh on NPU 0/1, En->De on NPU 2/3)..."
python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_zh.jsonl" \
    --output-dir "${OUT_ROOT}/en_zh/selective_retain" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_ZH}" \
    --tgt-lang zh \
    --policy selective_retain "${acoustic_args[@]}" \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_zh.json" \
    --chunk-ms "${CHUNK_MS}" \
    --device 0 &
P1=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_zh.jsonl" \
    --output-dir "${OUT_ROOT}/en_zh/no_retain" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_ZH}" \
    --tgt-lang zh \
    --policy no_retain \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_zh.json" \
    --chunk-ms "${CHUNK_MS}" \
    --device 1 &
P2=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_de.jsonl" \
    --output-dir "${OUT_ROOT}/en_de/selective_retain" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_DE}" \
    --tgt-lang de \
    --policy selective_retain "${acoustic_args[@]}" \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_de.json" \
    --chunk-ms "${CHUNK_MS}" \
    --device 2 &
P3=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_de.jsonl" \
    --output-dir "${OUT_ROOT}/en_de/no_retain" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_DE}" \
    --tgt-lang de \
    --policy no_retain \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_de.json" \
    --chunk-ms "${CHUNK_MS}" \
    --device 3 &
P4=$!

wait_for_workers "${P1}" "${P2}" "${P3}" "${P4}"

echo "[03] Step B: Running fixed_holdback & repeated_input with language-specific selective_retain budget targets..."
python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_zh.jsonl" \
    --output-dir "${OUT_ROOT}/en_zh/fixed_holdback" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_ZH}" \
    --tgt-lang zh \
    --policy fixed_holdback \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_zh.json" \
    --match-budget-from "${OUT_ROOT}/en_zh/selective_retain/turn_audit.jsonl" \
    --chunk-ms "${CHUNK_MS}" \
    --device 0 &
P5=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_zh.jsonl" \
    --output-dir "${OUT_ROOT}/en_zh/repeated_input" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_ZH}" \
    --tgt-lang zh \
    --policy repeated_input \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_zh.json" \
    --match-budget-from "${OUT_ROOT}/en_zh/selective_retain/turn_audit.jsonl" \
    --chunk-ms "${CHUNK_MS}" \
    --device 1 &
P7=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_de.jsonl" \
    --output-dir "${OUT_ROOT}/en_de/fixed_holdback" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_DE}" \
    --tgt-lang de \
    --policy fixed_holdback \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_de.json" \
    --match-budget-from "${OUT_ROOT}/en_de/selective_retain/turn_audit.jsonl" \
    --chunk-ms "${CHUNK_MS}" \
    --device 2 &
P6=$!

python3 stage01/run_stage1_streaming.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_de.jsonl" \
    --output-dir "${OUT_ROOT}/en_de/repeated_input" \
    --whisper-path "${WHISPER_PATH}" \
    --qwen-path "${QWEN_PATH}" \
    --simulsense-dir "${SIMULSENSE_DE}" \
    --tgt-lang de \
    --policy repeated_input \
    "${wait_args[@]}" --probe-ckpt "$PROBE_CKPT" \
    --heads-json "${CKPT_DIR}/top8_heads_de.json" \
    --match-budget-from "${OUT_ROOT}/en_de/selective_retain/turn_audit.jsonl" \
    --chunk-ms "${CHUNK_MS}" \
    --device 3 &
P8=$!

wait_for_workers "${P5}" "${P7}" "${P6}" "${P8}"

echo "[03] Step C: Evaluating & generating comparison tables (En->Zh & En->De)..."
python3 stage01/evaluate_stage1.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_zh.jsonl" \
    --tgt-lang zh \
    --exp-dirs \
        "${OUT_ROOT}/en_zh/no_retain" \
        "${OUT_ROOT}/en_zh/repeated_input" \
        "${OUT_ROOT}/en_zh/fixed_holdback" \
        "${OUT_ROOT}/en_zh/selective_retain" \
    --comet-model "${COMET_MODEL}" \
    --require-xcomet \
    --output-dir "${OUT_ROOT}/en_zh/eval"

python3 stage01/evaluate_stage1.py \
    --manifest-jsonl "${MANIFEST_ROOT}/test_en_de.jsonl" \
    --tgt-lang de \
    --exp-dirs \
        "${OUT_ROOT}/en_de/no_retain" \
        "${OUT_ROOT}/en_de/repeated_input" \
        "${OUT_ROOT}/en_de/fixed_holdback" \
        "${OUT_ROOT}/en_de/selective_retain" \
    --comet-model "${COMET_MODEL}" \
    --require-xcomet \
    --output-dir "${OUT_ROOT}/en_de/eval"

echo "[03] Done! Check:"
echo "  - ${OUT_ROOT}/en_zh/eval/comparison_table.md"
echo "  - ${OUT_ROOT}/en_de/eval/comparison_table.md"
