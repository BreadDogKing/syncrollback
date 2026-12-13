#!/usr/bin/env bash
set -euo pipefail

selection="${1:?Supply Stage A selection lock}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
run="$root/runs/en_zh_960ms_sft_v2_20261211_r1"
home_root="$(cd ../.. && pwd)"
output="$run/stage_b_once"
[[ "$(hostname -s)" != review-npu-node ]]

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/set_env.sh
fi
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HOME="$home_root/.cache/huggingface"
scoring_pythonpath="$home_root/projects/InfiniSST${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
export PYTHONPATH="$run/npu_run/python:$root${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
sha256sum --strict -c "$run/submission_code_models.sha256" "$run/submission_data.sha256"
score="$root/runs/stage1_xcomet_xl_smoke_20261210_r1"
sha256sum --strict -c "$score/inputs.sha256"
python3 -c 'import tbe, torch, torch_npu; assert torch.npu.is_available() and torch.npu.device_count() == 1'
python3 -m stage01.sft_v2_confirm reserve --selection "$selection"
exec > >(tee "$output/run.log") 2>&1
python3 -m stage01.sft_v2_confirm validate
checkpoint="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection"]["selected"]["checkpoint"]["path"])' "$output/reservation.json")"
xl="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection"]["scoring"]["xcomet"]["weights"]["path"])' "$output/reservation.json")"
infer=(--whisper-path "$home_root/models/whisper-large-v3" --qwen-path "$home_root/models/Qwen3-8B"
    --simulsense-dir "$root/assets/models/SimulSense/translation/en-zh" --streaming-prompt-mode standard
    --whisper-left-context-ms 15000 --whisper-do-normalize --explicit-end-of-speech --max-new-tokens 48
    --device npu:0 --tgt-lang zh --policy no_retain --chunk-ms 960 --disable-external-truncation
    --manifest-jsonl "$run/PRIVATE_confirm50.jsonl")
python3 -m stage01.run_stage1_streaming "${infer[@]}" --output-dir "$output/base_v2"
python3 -m stage01.run_stage1_streaming "${infer[@]}" --output-dir "$output/${checkpoint##*/}" --joint-sft-checkpoint "$checkpoint"
python3 -m stage01.sft_v2_confirm audit
python3 -m stage01.sft_v2_confirm score-inputs
PYTHONPATH="$scoring_pythonpath" python3 "$score/score.py" --checkpoint "$xl" \
    --input "$output/xcomet/input.jsonl" --output "$output/xcomet"
python3 -m stage01.sft_v2_confirm score-audit
printf '%s\n' SFT_V2_CONFIRM_COMPLETE_AWAITING_HUMAN_GATE
