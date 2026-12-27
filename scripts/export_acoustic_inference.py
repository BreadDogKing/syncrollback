"""Repackage pinned scikit-learn classifiers without the NumPy 2 training RNG."""
import argparse
from pathlib import Path
from hashlib import sha256

import joblib

from proposed_modules.adaptive_acoustic import AcousticDetector, INFERENCE_SHA256, TREE_SHA256


def export(source: Path, output: Path) -> None:
    detector = AcousticDetector(source)
    if detector.digests != TREE_SHA256:
        raise ValueError("Expected original training artifacts")
    output.mkdir(mode=0o700)
    for name, model in zip(TREE_SHA256, (detector.gate, detector.position), strict=True):
        model._feature_subsample_rng = None
        target = output / name
        joblib.dump(model, target, protocol=5)
        digest = sha256(target.read_bytes()).hexdigest()
        if digest != INFERENCE_SHA256[name]:
            raise ValueError(f"Unexpected export bytes for {name}. Check the source package versions.")
        print(name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
