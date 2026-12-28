#!/usr/bin/env bash
# Explicitly authorized two-node job. No retries. Worker index selects its local eight-rank arm.
set -euo pipefail
umask 077
mode="${1:?probe or train}"
root="${2:?absolute new shared run root}"
sha="${3:?approved launch or probe id}"
config="${4:?absolute worker environment script}"
[[ "$mode" == probe || "$mode" == train ]]
[[ "$root" = /* && "$config" = /* && -f "$config" && "$sha" =~ ^[0-9a-f]{64}$ ]]
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$mode" == probe ]]; then
    [[ "${AUTHORIZED_PROBE_ID:-}" == "$sha" ]]
    mkdir -m700 "$root"
    printf '%s\n' "$sha" > "$root/PROBE_ONLY"
else
    [[ ! -e "$root/PROBE_ONLY" && -f "$root/launch.json" ]]
    [[ ! -e "$root/ABORT" && ! -e "$root/fixed0" && ! -e "$root/fixed18" ]]
    [[ -z "$(git -C "$repo" status --porcelain)" ]]
fi
mkdir "$root/submission"
cp "$config" "$root/submission/env.sh"
git -C "$repo" rev-parse HEAD > "$root/submission/HEAD"
if [[ "$mode" == train ]]; then
    (cd "$repo" && python3 -B - "$root" "$sha" <<'PY'
from pathlib import Path
import sys
from scripts.paired_job import training_launch
from stage01.paired_safety import PairedGate
root = Path(sys.argv[1])
training_launch(root, sys.argv[2])
PairedGate(root, sys.argv[2], "fixed0", root/"fixed0", 0)
PY
    )
fi
set -a
source "$root/submission/env.sh"
set +a
sha256sum "$root/submission/"{env.sh,HEAD} "$repo/scripts/"{submit_paired.sh,run_paired_node.sh,paired_job.py,probe_ids.json} \
    "$repo/stage01/"{paired_runtime,paired_common,paired_probe,paired_safety,train_sft_v2}.py > "$root/submission/inputs.sha256"
if [[ "$mode" == train && "${PAIRED_BACKEND:-}" == vc ]]; then
    python3 -B "$repo/scripts/paired_job.py" train "$root" "$sha" --check-only
    git -C "$repo" ls-files -z -- stage01 proposed_modules third_party/OmniSTEval |
        while IFS= read -r -d '' path; do printf '%s\0' "$repo/$path"; done |
        xargs -0 sha256sum >> "$root/submission/inputs.sha256"
    name="sr-g2a-${sha:0:16}"
    vc list --show-all > "$root/submission/queue.log"
    if grep -Fq "$name" "$root/submission/queue.log"; then exit 1; fi
    printf -v cmd 'exec bash %q train %q auto %q' "$repo/scripts/run_paired_node.sh" "$root" "$sha"
    submit=(vc submit -p "${PARTITION:?}" -i "${IMAGE:?}" -j "$name"
            -n 2 -mt 2 -g 8 -c 160 -m 960g --nopassenv --cmd "$cmd")
    printf '%q ' "${submit[@]}" > "$root/submission/command.txt"
    "${submit[@]}" | tee "$root/submission/submit.log"
    grep -Eo 'job-[0-9]+-[[:alnum:]]+' "$root/submission/submit.log" | sort -u > "$root/submission/job_id.txt"
    [[ "$(wc -l < "$root/submission/job_id.txt")" == 1 ]]
    vc info -j "$(cat "$root/submission/job_id.txt")" > "$root/submission/admission.log"
    exit 0
fi
python3 -B "$repo/scripts/paired_job.py" "$mode" "$root" "$sha" > "$root/submission/job.json"
kubectl create --dry-run=server -f "$root/submission/job.json" -o json > "$root/submission/admission.json"
python3 -B - "$root/submission" <<'PYTHON'
import json,sys
from pathlib import Path
root = Path(sys.argv[1])
a,b = [json.loads((root/(name+".json")).read_bytes())["spec"] for name in ("job","admission")]
for key in ("maxRetry","minAvailable","minSuccess","policies"):
    if a[key]!=b.get(key): raise ValueError(f"Scheduler changed {key}")
x,y = a["tasks"][0],b["tasks"][0]
if len(b["tasks"])!=1 or y.get("maxRetry")!=0 or y.get("replicas")!=2: raise ValueError("Task policy drift")
for k in ("activeDeadlineSeconds","restartPolicy"):
    if x["template"]["spec"][k]!=y["template"]["spec"].get(k): raise ValueError("Pod policy drift")
for field in ("requests", "limits"):
    expected = x["template"]["spec"]["containers"][0].get("resources", {}).get(field)
    actual = y["template"]["spec"]["containers"][0].get("resources", {}).get(field)
    if expected != actual: raise ValueError("Scheduler changed container resources")
expected_affinity = x["template"]["spec"].get("affinity", {}).get("podAntiAffinity", {}).get("requiredDuringSchedulingIgnoredDuringExecution", [])
actual_affinity = y["template"]["spec"].get("affinity", {}).get("podAntiAffinity", {}).get("requiredDuringSchedulingIgnoredDuringExecution", [])
if expected_affinity != actual_affinity: raise ValueError("Scheduler changed pod anti-affinity")
PYTHON
kubectl create -f "$root/submission/job.json" -o name | tee "$root/submission/submit.log"
