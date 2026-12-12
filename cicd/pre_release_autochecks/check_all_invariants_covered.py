"""Existing release-workflow entry point for the unified pytest requirement audit."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    raise SystemExit(subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "--check-requirements", "cicd/tests"],
        cwd=root, check=False,
    ).returncode)
