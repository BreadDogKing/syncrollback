#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${OPEN_RUN:-$(dirname "$0")}"
root="$PWD"
arm="$1"; step="$2"; pin="$3"; rpin="$4"
[[ "$arm" =~ ^A(18|0)_(closed|open)$ ]]
quota="${BASH_REMATCH[1]}"
[[ "$step" =~ ^(64|128|250|500)$ ]]
folder="$root/eval/${arm}_$step"
ck="$root/train/$arm/step_$step"
receipt="$ck.ready"
mkdir "$folder"
exec > "$folder/run.log" 2>&1
date -Is
[[ "$(sha256sum eval.sha256|cut -d' ' -f1)" == "$pin" ]]
[[ "$(sha256sum "$receipt"|cut -d' ' -f1)" == "$rpin" ]]
sha256sum --strict --quiet --check eval.sha256
sha256sum --strict --quiet --check train.sha256
[[ "$(git -C code rev-parse HEAD)" == "$(cat commit)" ]]
set -a
source config.env
set +a
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then source /usr/local/Ascend/nnal/set_env.sh; fi
set -u
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root/code:$root/code/third_party/OmniSTEval:$ACOUSTIC_OVERLAY:$PYTHONPATH"
cards=8
args=(--cards "$cards" --inputs "$root" --checkpoint "$ck" --receipt "$receipt" --quota "$quota"
      --max-open-empty-turns 8 --whisper "$WHISPER" --qwen "$QWEN" --simulsense "$SIMULSENSE")
if [[ "$arm" == *_open ]]; then args+=(--open-empty); fi
cd "$folder"
pids=()
for rank in {0..7}; do
    mkdir "worker_$rank"
    (cd "worker_$rank" && exec python3 -Bu -m stage01.open_evaluate "${args[@]}" --rank "$rank" --output "$folder/shard_$rank") >"worker_$rank/log" 2>&1 &
    pids+=("$!")
done
ok=1
for rank in {0..7}; do
    rc=0
    wait "${pids[$rank]}" || rc=$?
    echo "$rc" > "worker_$rank/exit"
    if ((rc)); then ok=0; fi
done
[[ "$ok" == 1 ]]
score_args=("$root" "$folder" "$cards" "$receipt" "$QWEN")
python3 -Bu -m stage01.open_score pack "${score_args[@]}"
mkdir xl
(
    export ASCEND_RT_VISIBLE_DEVICES=0
    export PYTHONPATH="$XL_REPO:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
    cd "$root"
    sha256sum --quiet --check --strict xl.sha256
    cd "$folder/xl"
    exec python3 -Bu "$root/score_xl.py" --checkpoint "$XL" --input "$folder/xl.jsonl" --output "$folder/xl"
) >xl/log 2>&1 &
xlpid=$!
rc=0
ASCEND_RT_VISIBLE_DEVICES=1 python3 -Bu -m stage01.open_score judge "${score_args[@]}" > judge.log 2>&1 || rc=$?
wait "$xlpid" || rc=$?
[[ "$rc" == 0 ]]
python3 -Bu -m stage01.open_score finish "${score_args[@]}"
date -Is
