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
    python3 - "$root" "$sha" <<'PY'
from pathlib import Path
import hashlib, json, sys
root, expected = Path(sys.argv[1]), sys.argv[2]
raw = (root/'launch.json').read_bytes()
d = json.loads(raw)
if hashlib.sha256(raw).hexdigest()!=expected or d['decision']!='ALLOW_G2_A':
    raise ValueError('No matching written launch')
for key in ('baseline', 'approval'):
    if hashlib.sha256((root/(key+'.json')).read_bytes()).hexdigest()!=d[key]:
        raise ValueError('Approval or baseline drift')
PY
fi
mkdir "$root/submission"
cp "$config" "$root/submission/env.sh"
set -a
source "$root/submission/env.sh"
set +a
git -C "$repo" rev-parse HEAD > "$root/submission/HEAD"
sha256sum "$root/submission/"{env.sh,HEAD} "$repo/scripts/"{submit_paired.sh,run_paired_node.sh,paired_job.py,probe_ids.json} \
    "$repo/stage01/"{paired_runtime,paired_common,paired_probe,paired_safety,train_sft_v2}.py > "$root/submission/inputs.sha256"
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
