#!/usr/bin/env python3
"""Run all stdlib-only public experiment verifiers in one command."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFIERS = [
    ROOT / "docs/experiments/open_empty_20261230/verify.py",
    ROOT / "docs/experiments/open_empty_20261230/check_k6.py",
    ROOT / "docs/experiments/vc_results_20261231/check_vc_results.py",
]


def main() -> None:
    for script in VERIFIERS:
        subprocess.run([sys.executable, str(script)], check=True)
    print(f"ALL {len(VERIFIERS)} PUBLIC VERIFIERS PASSED")


if __name__ == "__main__":
    main()
