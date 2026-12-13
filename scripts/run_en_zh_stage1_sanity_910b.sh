#!/usr/bin/env bash
set -euo pipefail

output="${1:?Supply a new absolute output directory}"
[[ "$output" == /* ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
prior="$root/runs/en_zh_910b_20261208_r1"
assets="$root/assets/mustc_en_zh_20261207_r1"
home_root="$(cd ../.. && pwd)"
data_root="$home_root/data-set/Must-C/en-zh"
mkdir "$output"
exec > >(tee "$output/run.log") 2>&1

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$prior"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}"
sha256sum scripts/run_en_zh_stage1_sanity_910b.sh scripts/inspect_en_zh_stage1_sanity.py \
    proposed_modules/backbone_simulsense.py stage01/run_stage1_streaming.py \
    "$assets/calib_en_zh.jsonl" "$data_root/row/dev.tsv" > "$output/inputs.sha256"

python3 - "$assets/calib_en_zh.jsonl" "$data_root" "$output/sanity.jsonl" <<'PY'
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch_npu
import transformers

if not torch.npu.is_available() or transformers.__version__ != '4.57.6':
    raise RuntimeError('Require 910B and the Stage 0 Transformers overlay')
calibration = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
calibrated_ids = {row['id'] for row in calibration}
calibrated_spans = {}
for row in calibration:
    start = round(row['offset_sec'] * 16000)
    calibrated_spans.setdefault(Path(row['wav_path']).stem, []).append(
        (start, start + round(row['duration_sec'] * 16000))
    )
data_root = Path(sys.argv[2])
with (data_root / 'row/dev.tsv').open(newline='', encoding='utf-8') as handle:
    rows = list(csv.DictReader(handle, delimiter='\t'))
rows.sort(key=lambda row: hashlib.sha256(f"stage1-sanity-r1:{row['id']}".encode()).hexdigest())
selected = []
counts = Counter()
for row in rows:
    audio_path, offset, frames = row['audio'].rsplit(':', 2)
    talk = Path(audio_path).stem
    wave = data_root / 'data/dev/wav' / Path(audio_path).name
    duration = int(frames) / 16000
    start, end = int(offset), int(offset) + int(frames)
    overlaps_calibration = any(start < hi and lo < end for lo, hi in calibrated_spans.get(talk, ()))
    if row['id'] in calibrated_ids or overlaps_calibration or counts[talk] >= 3 or not 2 <= duration <= 12:
        continue
    if not row['src_text'].strip() or not row['tgt_text'].strip() or not wave.is_file():
        continue
    selected.append(dict(id=row['id'], wav_path=str(wave), offset_sec=int(offset) / 16000,
                         duration_sec=duration, source_text=row['src_text'], target_text=row['tgt_text']))
    counts[talk] += 1
    if len(selected) == 15:
        break
if len(selected) != 15 or len({row['id'] for row in selected}) != 15:
    raise RuntimeError(f'Expected 15 unique held-out dev rows, got {len(selected)}')
with Path(sys.argv[3]).open('x', encoding='utf-8') as handle:
    for row in selected:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
print('SANITY_INPUTS', len(selected), dict(counts), torch.npu.get_device_name(0))
PY

for mode in single_turn chunked_streaming; do
    chunk_ms=1000
    if [[ "$mode" == single_turn ]]; then chunk_ms=30000; fi
    python3 -m stage01.run_stage1_streaming \
        --manifest-jsonl "$output/sanity.jsonl" --output-dir "$output/$mode" \
        --whisper-path "$home_root/models/whisper-large-v3" \
        --qwen-path "$home_root/models/Qwen3-8B" \
        --simulsense-dir "$root/assets/models/SimulSense/translation/en-zh" \
        --tgt-lang zh --policy no_retain --chunk-ms "$chunk_ms" --device npu:0
done
python3 scripts/inspect_en_zh_stage1_sanity.py --manifest-jsonl "$output/sanity.jsonl" \
    --single-turn-dir "$output/single_turn" --chunked-dir "$output/chunked_streaming" \
    --output-json "$output/sanity_report.json"
