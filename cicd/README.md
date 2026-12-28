# JAXNS CI

The [requirements catalog](../docs/design/REQUIREMENTS.md) contains the scientific and engineering contracts. Mark each unit test with one or more stable IDs.

```python
@pytest.mark.requirement("REQ-102")
def test_whitened_slice_directions():
    ...
```

A marker belongs on the function, class, parametrized case or module whose assertions actually exercise the requirement. A shared module mark applies to every test in that module. Add an unused ID when introducing a requirement and retain the ID when editing its wording.

Full collection checks that every requirement has a collected unit test, each unit test names a requirement and every referenced ID exists. Individual files and node selections validate the selected cases. Run the complete check independently with `python -m pytest --collect-only --check-requirements cicd/tests`.

- `tests/` contains the deterministic unit and regression suite.
- `reviewer_autochecks/` audits the full collection on pull requests.
- Every Python version in CI runs the unit suite with `--check-requirements`.
  The same check covers both feature and release pull requests.
- `system_tests/` exercises composed public APIs against specifications in `docs/design/system_tests/` on release pull requests.
- `demos/` contains executable examples run after integration into develop.
- `benchmarks/` describes accuracy and performance measurements on controlled hardware.
- `testing/` contains test support and the requirement-link validator.
