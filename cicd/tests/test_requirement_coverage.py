"""Both directions of requirement traceability are enforced at collection."""

import pytest

from cicd.testing.requirement_coverage import coverage_errors, read_requirements


@pytest.mark.requirement("REQ-135")
def test_requirement_ids_are_independent_of_wording_and_order(tmp_path):
    catalog = tmp_path / "REQUIREMENTS.md"
    catalog.write_text("- **REQ-002** Second\n- **REQ-001** First, revised\n  continuation\n")
    assert read_requirements(catalog) == {"REQ-001", "REQ-002"}


@pytest.mark.requirement("REQ-135")
@pytest.mark.parametrize("text", [
    "", "- missing ID", "- **REQ-bad** Text",
    "- **REQ-001** First\n- **REQ-001** Duplicate",
])
def test_bad_or_duplicate_catalog_ids_fail(tmp_path, text):
    catalog = tmp_path / "REQUIREMENTS.md"
    catalog.write_text(text)
    with pytest.raises(ValueError):
        read_requirements(catalog)


@pytest.mark.requirement("REQ-136", "REQ-137", "REQ-141")
def test_many_to_many_marks_cover_all_requirements():
    cases = [
        ("mod/a", [pytest.mark.requirement("REQ-001", "REQ-002").mark]),
        ("mod/b[0]", [pytest.mark.requirement("REQ-002").mark]),
    ]
    assert coverage_errors({"REQ-001", "REQ-002"}, cases, complete=True) == []


@pytest.mark.requirement("REQ-136", "REQ-137", "REQ-141")
def test_missing_unknown_and_uncovered_report_cases_and_ids():
    cases = [
        ("mod/a", []),
        ("mod/b[bad]", [pytest.mark.requirement("REQ-099").mark]),
        ("other/b[bad]", [pytest.mark.requirement(42).mark]),
        ("other/c", [pytest.mark.requirement(label="REQ-001").mark]),
    ]
    errors = "\n".join(coverage_errors({"REQ-001"}, cases, complete=True))
    for fragment in ("mod/a covers no", "mod/b[bad] references unknown REQ-099",
                     "other/b[bad] has invalid", "other/c needs positional",
                     "REQ-001 has no collected unit test"):
        assert fragment in errors


@pytest.mark.requirement("REQ-136", "REQ-137", "REQ-141")
def test_selected_subset_checks_markers_without_demanding_other_cases():
    cases = [("one", [pytest.mark.requirement("REQ-001").mark])]
    assert not coverage_errors({"REQ-001", "REQ-002"}, cases, complete=False)
    assert coverage_errors({"REQ-001", "REQ-002"}, cases, complete=True) == [
        "REQ-002 has no collected unit test"
    ]
