#!/usr/bin/env bash
set -euo pipefail

mode="${1:?Use smoke or stage0}"
run_root="${2:?Supply a versioned run root with a wheels directory}"
attempt="${3:?Supply a unique attempt directory name}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
assets="$root/assets"
manifests="$assets/mustc_en_zh_20261207_r1"
whisper="${WHISPER_PATH:-$root/../../models/whisper-large-v3}"
qwen="${QWEN_PATH:-$root/../../models/Qwen3-8B}"
simulsense="$assets/models/SimulSense/translation/en-zh"
output="$run_root/$attempt"
case "$mode" in
    smoke) ;;
    stage0)
        smoke_gate="${4:?Supply the smoke acceptance file}"
        test -s "$smoke_gate"
        ;;
    *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac
mkdir "$output"
exec > >(tee "$output/run.log") 2>&1

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$run_root"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}"
python3 - <<'PY'
from importlib.metadata import version

import torch
import torch_npu
from peft import PeftModel
from transformers import Qwen3ForCausalLM, WhisperModel

assert torch.npu.is_available() and torch.npu.device_count() >= 1, 'No NPU; do not fall back to CPU'
for package in ('torch', 'torch-npu', 'transformers', 'peft', 'accelerate', 'numpy', 'soundfile'):
    print(package, version(package))
print('NPU available:', torch.npu.get_device_name(0))
PY

if [[ "$mode" == smoke ]]; then
    python3 - "$manifests/test_en_zh.jsonl" "$output/smoke.jsonl" <<'PY'
import json
import sys
from pathlib import Path

sample_ids = {'ted_1096_0', 'ted_1096_3', 'ted_1096_5'}
records = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
records = [record for record in records if record['id'] in sample_ids]
assert len(records) == len(sample_ids)
assert all(Path(record['wav_path']).is_file() for record in records)
Path(sys.argv[2]).write_text(''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in records))
PY
    python3 stage01/run_stage1_streaming.py \
        --manifest-jsonl "$output/smoke.jsonl" --output-dir "$output/predictions" \
        --whisper-path "$whisper" --qwen-path "$qwen" --simulsense-dir "$simulsense" \
        --tgt-lang zh --policy no_retain --disable-external-truncation --device npu:0
    python3 - "$output" <<'PY'
import json
import re
import sys
from pathlib import Path

output = Path(sys.argv[1])
manifest = [json.loads(line) for line in (output / 'smoke.jsonl').read_text().splitlines()]
predictions = [json.loads(line) for line in (output / 'predictions/instances.omnisteval.jsonl').read_text().splitlines()]
turns = [json.loads(line) for line in (output / 'predictions/turn_audit.jsonl').read_text().splitlines()]
assert len(predictions) == len(manifest) == 3
assert [item['index'] for item in predictions] == [item['id'] for item in manifest]
assert [turn['utt_id'] for turn in turns if turn['is_final_turn']] == [item['id'] for item in manifest]
assert all(len(re.findall(r'[\u4e00-\u9fff]', record['prediction'])) >= 2 for record in predictions), predictions
assert len({record['prediction'] for record in predictions}) == len(manifest), predictions
print('Smoke predictions:', [record['prediction'] for record in predictions])
(output / 'acceptance.json').write_text(json.dumps({'accepted': True, 'samples': len(predictions)}) + '\n')
PY
else
    python3 - "$smoke_gate" <<'PY'
import json
import sys
from pathlib import Path

gate = json.loads(Path(sys.argv[1]).read_text())
assert gate['accepted'] is True and gate['samples'] == 3
PY
    python3 stage01/train_probe.py \
        --manifest-jsonl "$manifests/probe_train.jsonl" --whisper-path "$whisper" \
        --output-ckpt "$output/probe.pt" --cache-pt "$output/probe_whisper_cache.pt" \
        --device npu:0 --epochs 8 --batch-size 16
    python3 stage01/calibrate_heads.py \
        --manifest-jsonl "$manifests/calib_en_zh.jsonl" --whisper-path "$whisper" \
        --qwen-path "$qwen" --simulsense-dir "$simulsense" --tgt-lang zh \
        --output-json "$output/top8_heads_zh.json" --top-k 8 --max-samples 500 --device npu:0
    test -s "$output/probe.pt"
    test -s "$output/top8_heads_zh.json"
fi
