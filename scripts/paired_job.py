"""Render one Volcano job using the site's approved pod template and explicit probe budget."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import re


def training_launch(root, identifier):
    """Check the same written authorization at submission and on both nodes."""
    def pinned(name, expected):
        raw = (root/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Launch input drift: " + name)
        return raw

    item = json.loads(pinned("launch.json", identifier))
    if (item["decision"] != "ALLOW_G2_A" or not item["reviewer"].strip()
            or not re.fullmatch("[0-9a-f]{64}", item["run_id"])
            or item["steps_per_arm"] != 500 or item["monitor_steps"] != [64, 128, 250]
            or (root/"PROBE_ONLY").exists() or (root/"ABORT").exists()):
        raise ValueError("Missing authorization or unexpected paired schedule")
    if (root/"submission/HEAD").read_text().strip() != item["code_commit"]:
        raise ValueError("Unapproved Git snapshot")
    pinned("submission/env.sh", item["environment_sha256"])
    pinned("approval.json", item["approval"])
    base = json.loads(pinned("baseline.json", item["baseline"]))
    pinned("baseline.turns", base["trajectory_sha"])
    if base["approval"] != item["approval"]:
        raise ValueError("Baseline approval mismatch")
    return item


def approved(mode, identifier, root, catalog, env):
    if not re.fullmatch("[a-f0-9]{64}", identifier):
        raise ValueError("Invalid run ID")
    if mode == "probe":
        item = next(x for x in catalog if x["PROBE_ID"] == identifier)
        for key in ("INJECT", "SECONDS_TO_TEST", "JOB_WALL_SECONDS"):
            if env.get(key) != str(item[key]):
                raise ValueError("Unapproved probe config "+key)
    else:
        item = training_launch(root, identifier)
        for key in ("CATCHUP_SECONDS", "REVIEW_SECONDS", "JOB_WALL_SECONDS"):
            if type(item.get(key)) is not int or item[key] <= 0 or str(item[key]) != env.get(key):
                raise ValueError("Unapproved timing "+key)
    return int(item["JOB_WALL_SECONDS"])


def render(root, identifier, mode, wall, repo, pod, env):
    name = "r18-"+mode+"-"+identifier[:16]
    labels = {"paired-id": name}
    resources = {"cpu": "160", "memory": "960Gi", env["NPU_RESOURCE"]: "8"}
    policies = [{"event": event, "action": "TerminateJob"} for event in ("PodFailed", "PodEvicted", "TaskFailed")]
    if len(pod["containers"]) != 1 or pod.get("initContainers"):
        raise ValueError("Expected a single worker container")
    worker = pod["containers"][0]
    worker.update(name="worker", image=env["IMAGE"], resources=dict(requests=resources, limits=resources),
                  command=["bash", str(repo/"scripts/run_paired_node.sh"), mode, str(root), "auto", identifier],
                  args=[])
    pod.update(restartPolicy="Never", activeDeadlineSeconds=wall, terminationGracePeriodSeconds=90)
    anti = pod.setdefault("affinity", {}).setdefault("podAntiAffinity", {})
    anti.setdefault("requiredDuringSchedulingIgnoredDuringExecution", []).append(
        dict(labelSelector=dict(matchLabels=labels), topologyKey="kubernetes.io/hostname"))
    task = dict(replicas=2, minAvailable=2, name="worker", maxRetry=0,
                template=dict(metadata=dict(labels=labels), spec=pod))
    return dict(apiVersion="batch.volcano.sh/v1alpha1", kind="Job", metadata=dict(name=name),
                spec=dict(minAvailable=2, minSuccess=2, schedulerName="volcano", queue=env["PARTITION"],
                          plugins=dict(env=[]), policies=policies, maxRetry=0, tasks=[task]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "train"])
    p.add_argument("root", type=Path)
    p.add_argument("identifier")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    base = Path(__file__).resolve().parents[1]
    wall = approved(args.mode, args.identifier, args.root,
                    json.loads((base/"scripts/probe_ids.json").read_bytes()), os.environ)
    if not args.check_only:
        spec = json.loads(Path(os.environ["POD_SPEC_JSON"]).read_bytes())
        print(json.dumps(render(args.root, args.identifier, args.mode, wall, base, spec, os.environ), indent=2))
