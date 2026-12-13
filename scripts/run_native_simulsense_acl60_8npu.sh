#!/usr/bin/env bash
set -euo pipefail

run="${1:?absolute run directory required}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="$(cd "$root/../.." && pwd)"
infinisst="$base/projects/InfiniSST"
data="$base/data-set/ACL60_mustc_en-zh_20261202_r1/en-zh"
upstream="$run/upstream"
out="$run/evaluation"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
cd "$upstream"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HOME="$base/.cache/huggingface"
export SIMULSENSE_LLM_PATH="$base/models/Qwen3-8B" SIMULSENSE_WHISPER_PATH="$base/models/whisper-large-v3"
export SIMULSENSE_ATTN_IMPLEMENTATION=sdpa
native_path="$run/python:$upstream:$upstream/fairseq:$upstream/SimulEval:$upstream/simulstream${PYTHONPATH:+:$PYTHONPATH}"
alignment_python="$base/miniconda3/envs/infinisst/bin/python"
comet="$HF_HOME/hub/models--Unbabel--XCOMET-XXL/snapshots/873bac1b1c461e410c4a6e379f6790d3d1c7c214/checkpoints/model.ckpt"
sha256sum "$root/scripts/"{native_simulsense_infer.py,convert_native_simulsense.py,summarize_native_simulsense.py,run_native_simulsense_acl60_8npu.sh} \
    "$infinisst/scripts/eval/"{align_instances_vecalign,reference_atoms,score_vecalign_laal,score_session_comet}.py \
    "$data/"{dev,tst-COMMON}{.tsv,_full.source,_full.target} "$run/upstream_runtime.patch" > "$out/inputs.sha256"

python3 -c 'import torch, torch_npu; count = torch.npu.device_count(); print("NPU_COUNT", count); assert count == 8, count'
mkdir "$out/manifests" "$out/workers"
python3 - "$data" "$out/manifests" <<'PY'
import csv
import sys
from pathlib import Path

data, output = map(Path, sys.argv[1:])
jobs = []
for split, original in [('dev', 'dev'), ('eval', 'tst-COMMON')]:
    sources = (data / f'{original}_full.source').read_text().splitlines()
    references = (data / f'{original}_full.target').read_text().splitlines()
    assert len(sources) == len(references) == len(set(sources)) == 5
    for index, (source, reference) in enumerate(zip(sources, references)):
        job = f'{split}_{index}'
        (output / f'{job}.source').write_text(source + '\n')
        (output / f'{job}.target').write_text(reference + '\n')
        jobs.append(job)
assert len(jobs) == 10

first_talk = Path((output / 'dev_0.source').read_text().strip()).stem
lines = (data / 'dev.tsv').read_bytes().splitlines(keepends=True)
reader = csv.reader((line.decode('utf-8') for line in lines), delimiter='\t')
id_column = next(reader).index('id')
end = reader.line_num
header = lines[:end]
selected = []
for row in reader:
    start, end = end, reader.line_num
    if row and row[id_column].rsplit('_', 1)[0] == first_talk:
        selected.extend(lines[start:end])
if not selected:
    raise ValueError(f'No dev reference rows for first WAV: {first_talk}')
(output / 'dev_0.tsv').write_bytes(b''.join(header + selected))
PY
sha256sum "$out/manifests/dev_0.tsv" >> "$out/inputs.sha256"

infer_one() {
    local name="$1" device="$2" split="${1%_*}" original
    original=dev
    if [[ "$split" == eval ]]; then original=tst-COMMON; fi
    echo "START_TALK $name npu:$device"
    PYTHONPATH="$native_path" python3 "$root/scripts/native_simulsense_infer.py" \
        --upstream "$upstream" --device "$device" --models "$root/assets/models/SimulSense" \
        --sources "$out/manifests/$name.source" --references "$out/manifests/$name.target" \
        --reference-tsv "$data/$original.tsv" --output-dir "$out/workers/$name" \
        > "$out/workers/$name.log" 2>&1 || return 1
    echo "FINISH_TALK $name npu:$device"
}

score_split() (
    cd "$infinisst"
    local name="$1" tsv="$2" sources="$3" targets="$4"
    shift 4
    local scored="$out/$name" visible="${ASCEND_RT_VISIBLE_DEVICES:-0}"
    mkdir "$scored"
    python3 "$root/scripts/convert_native_simulsense.py" --sources "$sources" --references "$targets" \
        --output "$scored/instances.log" "$@"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$alignment_python" "$infinisst/scripts/eval/align_instances_vecalign.py" \
        --instances-log "$scored/instances.log" --reference-tsv "$tsv" \
        --output "$scored/aligned.jsonl" --vecalign-dir "$base/projects/SEGALE/vecalign" \
        --laser-model-dir "$base/models/laser2" --torch-threads 8
    python3 "$infinisst/scripts/eval/score_vecalign_laal.py" --instances-log "$scored/instances.log" \
        --alignments "$scored/aligned.jsonl" --reference-tsv "$tsv" --output "$scored/latency.json" \
        --latency-unit char
    ASCEND_RT_VISIBLE_DEVICES="${visible%%,*}" python3 "$infinisst/scripts/eval/score_session_comet.py" \
        --instances-log "$scored/instances.log" --alignments "$scored/aligned.jsonl" \
        --reference-tsv "$tsv" --output "$scored/comet.json" --comet-model "$comet" --device npu
    python3 "$root/scripts/summarize_native_simulsense.py" "$scored" "$tsv"
)

infer_one dev_0 0
score_split smoke "$out/manifests/dev_0.tsv" "$out/manifests/dev_0.source" "$out/manifests/dev_0.target" \
    "$out/workers/dev_0/predictions.jsonl"
echo 'FULL_TALK_SMOKE_PASS'

jobs=(dev_1 dev_2 dev_3 dev_4 eval_0 eval_1 eval_2 eval_3 eval_4)
pids=()
for device in {0..7}; do
    (
        for ((index=device; index<${#jobs[@]}; index+=8)); do
            infer_one "${jobs[index]}" "$device" || exit 1
        done
    ) &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then echo 'FATAL: native inference worker failed'; exit 1; fi

score_split dev "$data/dev.tsv" "$data/dev_full.source" "$data/dev_full.target" \
    "$out/workers"/dev_*/predictions.jsonl
score_split eval "$data/tst-COMMON.tsv" "$data/tst-COMMON_full.source" "$data/tst-COMMON_full.target" \
    "$out/workers"/eval_*/predictions.jsonl
if rg -n -i 'Traceback \(most recent call last\)|out of memory|segmentation fault|EZ1001|RuntimeError:' "$out/workers"/*.log; then
    echo 'FATAL: inference logs contain a fatal marker'; exit 1
fi
printf '%s\n' 'dev=5 eval=5 score_gate=passed' > "$out/SUCCESS"
