"""Audit the entire pytest collection, including parametrized and inherited marks."""

import subprocess
import sys
from pathlib import Path


def test_all_unit_requirements_have_collected_witnesses() -> None:
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "--check-requirements", "cicd/tests"],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
