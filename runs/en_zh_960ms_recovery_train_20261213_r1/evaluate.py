"""Paired held-out replay, without opening the confirmation cohort."""

from __future__ import annotations

import json
from pathlib import Path
import sys


RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
REPLAY = RUN.parent / "en_zh_960ms_sft_recovery_pairs_20261213_r1"
REFERENCE = RUN.parent / "en_zh_sft_v2_history_swap_20261213_r2"
ANCHOR = RUN.parent / "en_zh_960ms_sft_v2_20261212_r3/npu_run/train/step_1000"


def checked_replay(out, arms):
    sys.modules.setdefault("bitsandbytes", None)
    sys.path[:0] = [str(REPLAY), str(REFERENCE)]
    from diagnostic import dump, first_decision
    from replay import load_cohort, replay, summarize
    import numpy
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256

    audit, pairs, audio = load_cohort()
    old_results = json.loads((REPLAY / "npu_run/step_1000.json").read_text())
    if [row["id"] for row in old_results] != [row["id"] for row in pairs]:
        raise ValueError("Reference replay is missing or reordered")
    summary = {}
    for name in arms:
        checkpoint = ANCHOR if name == "anchor" else out / name / "step_32"
        model = WhisperQwenSTModel.from_simulsense_dir(
            **PROTOCOL, device="npu:0", whisper_path=str(ROOT.parent.parent / "models/whisper-large-v3"),
            qwen_path=str(ROOT.parent.parent / "models/Qwen3-8B"),
            simulsense_dir=str(ROOT / "assets/models/SimulSense/translation/en-zh"),
            joint_sft_checkpoint=str(checkpoint),
        )
        with torch.inference_mode():
            rows = [replay(model, pair, audio[pair["id"]], first_decision, torch, numpy) for pair in pairs]
        del model
        torch.npu.empty_cache()
        if name == "anchor":
            for left, right in zip(old_results, rows):
                if any(left[history][key] != right[history][key] for history in ("complete", "withheld")
                       for key in ("ids", "stop_reason")):
                    raise RuntimeError(f"Anchor replay changed on {left['id']}")
        if any(row[history]["stop_reason"] not in {"eos", "max_tokens"}
               for row in rows for history in ("complete", "withheld")):
            raise RuntimeError(f"Unexpected recovery replay stop: {name}")
        dump(out / f"{name}_mechanism.json", rows)
        summary[name] = {"checkpoint_sha256": sha256(checkpoint / "checkpoint.json"), "groups": summarize(rows)}
        print("RECOVERY_SFT_MECHANISM_COMPLETE", name, len(rows), flush=True)
    dump(out / f"mechanism_{'_'.join(arms)}.json", {"arms": summary, "pairs_sha256": audit["pairs_sha256"],
                                                    "confirm50_opened": False})


if __name__ == "__main__":
    checked_replay(Path(sys.argv[1]), sys.argv[2:])
