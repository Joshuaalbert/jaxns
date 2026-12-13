# Reviewer checks

The reviewer job collects the entire unit suite with pytest and validates the links from each collected case to the design requirements. This also covers marks inherited from a module, class or parametrization. The unit suite includes the checks for repository layout, pytree dataclass mutability and array-shape documentation.

Run `python -m pytest --collect-only --check-requirements cicd/tests` to audit every link without running the scientific computations. Run the tests themselves to see whether their assertions pass.
