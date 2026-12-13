#!/usr/bin/env bash
set -euo pipefail

output="${1:?Supply new absolute run directory}"
submission="${2:?Supply frozen v2 submission directory}"
[[ "$output" == /* && "$submission" == /* ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
home_root="$(cd ../.. && pwd)"
wheels="$root/runs/en_zh_910b_20261208_r1"
r1="$root/runs/en_zh_960ms_pilot_20261211_r1"
[[ "$(hostname -s)" != review-npu-node ]]
mkdir "$output"
exec > >(tee "$output/run.log") 2>&1

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/set_env.sh
fi
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=600
(cd "$wheels" && sha256sum --strict --check wheels.SHA256SUMS)
scoring_pythonpath="$home_root/projects/InfiniSST${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$wheels"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
python3 - <<'PY'
import socket
import tbe
import torch
import torch_npu
import transformers

assert torch.npu.is_available() and torch.npu.device_count() == 8
assert transformers.__version__ == '4.57.6'
assert socket.gethostname().split('.', 1)[0] != 'review-npu-node'
print('SFT_V2_RUNTIME_PASS', socket.gethostname(), torch.__version__, torch.npu.get_device_name(0))
PY

model=(--whisper-path "$home_root/models/whisper-large-v3" --qwen-path "$home_root/models/Qwen3-8B"
    --simulsense-dir "$root/assets/models/SimulSense/translation/en-zh")
infer=("${model[@]}" --streaming-prompt-mode standard --whisper-left-context-ms 15000
    --whisper-do-normalize --explicit-end-of-speech --max-new-tokens 48 --device npu:0
    --tgt-lang zh --policy no_retain --chunk-ms 960 --disable-external-truncation)

decode() {
    local arm="$1"
    shift
    for split in sanity15 holdout20; do
        python3 -m stage01.run_stage1_streaming "${infer[@]}" "$@" \
            --manifest-jsonl "$r1/$split.jsonl" --output-dir "$output/${split}_${arm}"
    done
}

for split in sanity15 holdout20; do
    mkdir "$output/${split}_base_r1"
    cp "$r1/npu_run/${split}_base/"{run_summary.json,instances.omnisteval.jsonl,turn_audit.jsonl} \
        "$output/${split}_base_r1/"
done
decode base_v2
python3 -m stage01.verify_sft_v2_base --run-root "$output" --pilot-root "$r1"
printf '%s\n' SFT_V2_BASE_DECODE_COMPLETE

torchrun --standalone --nproc-per-node=8 --module stage01.train_sft_v2 smoke \
    "${model[@]}" --manifest "$submission/smoke.jsonl" --output-dir "$output/smoke"
python3 -m stage01.train_sft_v2 reload \
    "${model[@]}" --manifest "$submission/smoke.jsonl" --output-dir "$output/smoke"
test -s "$output/smoke/reload_pass.json"

torchrun --standalone --nproc-per-node=8 --module stage01.train_sft_v2 train \
    "${model[@]}" --manifest "$submission/train.jsonl" --output-dir "$output/train"
for step in 64 128 250 500 1000; do
    decode "step_$step" --joint-sft-checkpoint "$output/train/step_$step"
done
python3 -m stage01.sft_v2_eval evaluate --run-root "$output" --output "$output/stage_a.json"
printf '%s\n' SFT_V2_STAGE_A_DECODE_COMPLETE_AWAITING_REVIEW

xcomet_ref="$root/runs/stage1_xcomet_xl_smoke_20261210_r1"
export HF_HOME="$home_root/.cache/huggingface"
xl="$HF_HOME/hub/models--Unbabel--XCOMET-XL/snapshots/6a123c5e8e6dccab25e5fcffa3c8b417abadb462/checkpoints/model.ckpt"
score_dir="$output/stage_a_xcomet"
score_args=(--evaluation "$output/stage_a.json" --score-dir "$score_dir" --checkpoint "$xl")
sha256sum --strict --check "$xcomet_ref/inputs.sha256"
python3 -m stage01.stage_a_xcomet prepare "${score_args[@]}"
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="$scoring_pythonpath" \
    python3 "$xcomet_ref/score.py" --checkpoint "$xl" --input "$score_dir/input.jsonl" --output "$score_dir"
python3 -m stage01.stage_a_xcomet collect "${score_args[@]}"
printf '%s\n' SFT_V2_STAGE_A_XCOMET_COMPLETE
