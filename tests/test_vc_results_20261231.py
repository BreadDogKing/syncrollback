"""Regression test ensuring all offline public experiment verifiers pass."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_verifiers_all_pass() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_public_results.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "ALL 3 PUBLIC VERIFIERS PASSED" in res.stdout
