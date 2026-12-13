"""Read the early checkpoint under the frozen Stage A scoring rules."""

import json
from pathlib import Path
import sys

from stage01 import sft_v2_eval as scoring


MANIFEST_SHA = "3f75fd520aa730e54876458ae65cd9a46ed7af79cdf35c4747af7dc352045af0"


def main(output: Path, checkpoint: Path, pilot: Path) -> None:
    checkpoint = checkpoint.resolve()
    weights = scoring._checkpoint(checkpoint, 64)
    if weights["metadata"]["train_manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Checkpoint does not match the frozen short-window manifest")
    report = {"scope": "diagnostic first save; not full Stage A, not selection", "checkpoint": weights,
              "scoring": scoring._scoring(), "splits": {}, "confirm50_opened": False}
    wav_info = {}
    for split in ("sanity15", "holdout20"):
        records, provenance = scoring._manifest(pilot / f"{split}.jsonl", split, wav_info)
        arms = {arm: scoring._read_arm(output / f"{split}_{arm}", records, arm)
                for arm in ("base_v2", "step_64")}
        if arms["step_64"]["config"]["joint_sft_checkpoint"] != str(checkpoint):
            raise ValueError(f"Wrong step64 weight source for {split}")
        report["splits"][split] = {"manifest": provenance, "arms": arms,
            "paired": scoring._paired(arms["base_v2"]["metrics"], arms["step_64"]["metrics"])}
    with (output / "early_screen.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print("STEP64_EARLY_SCREEN_COMPLETE")


if __name__ == "__main__":
    main(*(Path(argument) for argument in sys.argv[1:]))
