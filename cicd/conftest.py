"""Check requirement links from the pytest items, including inherited and param marks."""

from pathlib import Path

import pytest

from cicd.testing.requirement_coverage import coverage_errors, read_requirements


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--check-requirements", action="store_true",
        help="Require every catalog ID to be covered in this collection.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    root = Path(__file__).resolve().parents[1]
    units = root / "cicd" / "tests"
    # Check the collected universe before pytest applies -k / -m. A path
    # selection validates only its own links; CI explicitly requests both directions.
    paths = [Path(arg.split("::")[0]).resolve() for arg in config.args if "::" not in arg]
    complete = config.getoption("--check-requirements") or any(
        path in (root, units.parent, units) for path in paths
    )
    cases = [(item.nodeid, item.iter_markers("requirement"))
             for item in items if item.path.is_relative_to(units)]
    if not cases and not complete:
        return
    try:
        requirements = read_requirements(root / "docs" / "design" / "REQUIREMENTS.md")
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    errors = coverage_errors(requirements, cases, complete=complete)
    if errors:
        raise pytest.UsageError("Requirement coverage errors\n" + "\n".join(errors))
