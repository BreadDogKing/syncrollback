#!/usr/bin/env bash
set -euo pipefail

output="${1:?Supply a new absolute output directory}"
[[ "$output" == /* ]]
mode="${2:-run}"
[[ $# -le 2 && ( "$mode" == run || "$mode" == --preflight-only ) ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
prior="$root/runs/en_zh_910b_20261208_r1"
sanity_manifest="$prior/stage1_sanity_r2/sanity.jsonl"
pilot_root="$root/runs/stage1_pilot_manifest_20261209_r2"
holdout_manifest="$pilot_root/protocol_holdout_20.jsonl"
home_root="$(cd ../.. && pwd)"
whisper="$home_root/models/whisper-large-v3"
qwen="$home_root/models/Qwen3-8B"
simulsense_root="$root/assets/models/SimulSense"
simulsense="$simulsense_root/translation/en-zh"
weights_manifest="$simulsense_root/WEIGHTS_MANIFEST.json"
mkdir "$output"
exec > >(tee "$output/run.log") 2>&1

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
(cd "$prior" && sha256sum --check wheels.SHA256SUMS)
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$prior"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}"

test -d "$whisper"
test -d "$qwen"
test -s "$simulsense/adapter_config.json"
test -s "$simulsense/adapter_model.safetensors"
test -s "$simulsense/model.pt"
(cd "$pilot_root" && sha256sum --check SHA256SUMS)
python3 - "$weights_manifest" "$simulsense_root" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
asset_root = Path(sys.argv[2])
for relative_path, expected in manifest.items():
    if not relative_path.startswith("translation/en-zh/"):
        continue
    path = asset_root / relative_path
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise RuntimeError(f"Missing or wrong-sized SimulSense weight: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise RuntimeError(f"SimulSense weight checksum mismatch: {path}")
print("SIMULSENSE_EN_ZH_WEIGHTS_PASS")
PY
sha256sum \
    "${BASH_SOURCE[0]}" \
    stage01/prompt_diagnostic.py \
    stage01/acoustic_diagnostic.py \
    stage01/run_stage1_streaming.py \
    stage01/stage1_sharding.py \
    proposed_modules/backbone_simulsense.py \
    "$sanity_manifest" "$holdout_manifest" \
    "$weights_manifest" \
    "$simulsense/adapter_config.json" "$simulsense/adapter_model.safetensors" \
    "$simulsense/model.pt" > "$output/inputs.sha256"

python3 - "$sanity_manifest" "$holdout_manifest" <<'PY'
import json
import sys
from pathlib import Path

manifests = []
for manifest_path in sys.argv[1:]:
    records = [
        json.loads(line)
        for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [str(record.get("id") or "") for record in records]
    if len(ids) != len(set(ids)) or not ids or any(not uid for uid in ids):
        raise RuntimeError(f"Invalid IDs in {manifest_path}")
    if any(not Path(record["wav_path"]).is_file() for record in records):
        raise RuntimeError(f"Missing WAV input in {manifest_path}")
    manifests.append((records, set(ids)))
if manifests[0][1] & manifests[1][1]:
    raise RuntimeError("The 15-row sanity and 20-row protocol holdout overlap")
if len(manifests[0][0]) != 15 or len(manifests[1][0]) != 20:
    raise RuntimeError("Expected exactly 15 sanity and 20 independent holdout rows")
print("DIAGNOSTIC_INPUTS_PASS", len(manifests[0][0]), len(manifests[1][0]))
PY

if [[ "$mode" == --preflight-only ]]; then
    python3 -m stage01.run_stage1_streaming --help > "$output/streaming_help.txt"
    python3 -m stage01.acoustic_diagnostic --help > "$output/report_help.txt"
    printf '%s\n' 'ACOUSTIC_DIAGNOSTIC_PREFLIGHT_PASS'
    exit 0
fi

python3 - <<'PY' | tee "$output/runtime.log"
import torch
import torch_npu
import transformers
import sacrebleu

if not torch.npu.is_available() or torch.npu.device_count() < 8:
    raise RuntimeError("Require at least eight Ascend NPUs; CPU fallback is forbidden")
if transformers.__version__ != "4.57.6":
    raise RuntimeError(f"Unexpected Transformers version: {transformers.__version__}")
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("sacrebleu", sacrebleu.__version__)
print("NPU count", torch.npu.device_count())
print("NPU 0", torch.npu.get_device_name(0))
PY

python3 - "$sanity_manifest" "$holdout_manifest" "$output/combined_35.jsonl" <<'PYINPUT'
import json
import sys
from pathlib import Path

rows = []
for path in sys.argv[1:3]:
    rows.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
Path(sys.argv[3]).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
PYINPUT
sha256sum "$output/combined_35.jsonl" >> "$output/inputs.sha256"

run_condition() {
    local condition="$1"
    local device="$2"
    local flags=()
    if [[ "$condition" == *mask* ]]; then
        flags+=(--whisper-padding-mask)
    fi
    if [[ "$condition" == *window* ]]; then
        flags+=(--whisper-left-context-ms 0)
    fi
    if [[ "$condition" == *normalize* ]]; then
        flags+=(--whisper-do-normalize)
    fi
    python3 -m stage01.run_stage1_streaming \
        --manifest-jsonl "$output/combined_35.jsonl" \
        --output-dir "$output/$condition" \
        --whisper-path "$whisper" \
        --qwen-path "$qwen" \
        --simulsense-dir "$simulsense" \
        --tgt-lang zh \
        --policy no_retain \
        --disable-external-truncation \
        --streaming-prompt-mode standard \
        --chunk-ms 1000 \
        --device "npu:$device" \
        "${flags[@]}" \
        > "$output/$condition.log" 2>&1
}

conditions=(baseline mask window normalize mask_window mask_normalize window_normalize mask_window_normalize)
pids=()
for device in "${!conditions[@]}"; do
    run_condition "${conditions[$device]}" "$device" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
if [[ "$failed" -ne 0 ]]; then
    printf '%s\n' "One or more acoustic arms failed; see per-arm logs under $output" >&2
    exit 1
fi

python3 -m stage01.acoustic_diagnostic \
    --sanity-manifest "$sanity_manifest" \
    --holdout-manifest "$holdout_manifest" \
    --run-root "$output"
printf '%s\n' 'ACOUSTIC_DIAGNOSTIC_COMPLETE inspect acoustic_diagnostic_report.json'
