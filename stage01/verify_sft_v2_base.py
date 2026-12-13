"""Check complete matched base_v2 decode before any SFT update is allowed."""

from __future__ import annotations

import argparse
from pathlib import Path

from stage01.sft_v2_eval import _manifest, _provenance, _read_arm
from stage01.train_multiturn_sft import _write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    args = parser.parse_args()
    splits, wav_info = {}, {}
    for split in ("sanity15", "holdout20"):
        rows, manifest = _manifest(args.pilot_root / f"{split}.jsonl", split, wav_info)
        new = _read_arm(args.run_root / f"{split}_base_v2", rows, "base_v2")
        old = {}
        for name in ("run_summary.json", "instances.omnisteval.jsonl", "turn_audit.jsonl"):
            old[name] = _provenance(args.run_root / f"{split}_base_r1" / name)
            source = _provenance(args.pilot_root / "npu_run" / f"{split}_base" / name)
            if source["sha256"] != old[name]["sha256"]:
                raise ValueError(f"Archived r1 baseline drifted: {split}/{name}")
        splits[split] = {"manifest": manifest, "base_v2": new, "r1_base_archive": old}
    _write_json(args.run_root / "base_v2_gate.json", {"complete": True, "splits": splits})


if __name__ == "__main__":
    main()
