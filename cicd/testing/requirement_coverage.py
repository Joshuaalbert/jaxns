"""Resolve pytest's collected unit cases against the canonical requirement IDs."""

import re
from collections.abc import Iterable
from pathlib import Path

import pytest

ID_PATTERN = re.compile(r"REQ-[0-9]{3,}")


def read_requirements(path: Path) -> set[str]:
    """Read the ID of every Markdown list entry, including wrapped descriptions."""
    identifiers = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.startswith("- "):
            continue
        entry = re.fullmatch(r"- \*\*(REQ-[0-9]{3,})\*\*\s+\S.*", line)
        if entry is None:
            raise ValueError(f"{path}:{number} has a missing or malformed requirement ID")
        identifier = entry[1]
        if identifier in identifiers:
            raise ValueError(f"{path}:{number} repeats {identifier}")
        identifiers.add(identifier)
    if not identifiers:
        raise ValueError(f"{path} contains no requirements")
    return identifiers


def coverage_errors(
    requirements: set[str],
    cases: Iterable[tuple[str, Iterable[pytest.Mark]]],
    *,
    complete: bool,
) -> list[str]:
    """Check links per collected case, then their union for a complete suite."""
    covered = set()
    errors = []
    for nodeid, markers in cases:
        identifiers = set()
        for mark in markers:
            if mark.kwargs or not mark.args:
                errors.append(f"{nodeid} needs positional requirement IDs")
            for identifier in mark.args:
                if type(identifier) is not str or not ID_PATTERN.fullmatch(identifier):
                    errors.append(f"{nodeid} has invalid requirement ID {identifier!r}")
                elif identifier not in requirements:
                    errors.append(f"{nodeid} references unknown {identifier}")
                else:
                    identifiers.add(identifier)
        if not identifiers:
            errors.append(f"{nodeid} covers no known requirement")
        covered.update(identifiers)
    if complete:
        errors.extend(f"{req} has no collected unit test" for req in sorted(requirements - covered))
    return errors
