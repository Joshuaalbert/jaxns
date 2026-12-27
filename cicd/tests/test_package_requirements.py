"""Public contracts and release evidence that are independent of a sampled tree."""

import ast
import csv
import inspect
import re
from pathlib import Path
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np
import pytest

from cicd.tests.distributed_support import make_toy_model
from cicd.tests.stiff_ridge import DIMENSION
from cicd.tests.test_constrained_sampler import _request
from cicd.tests.test_distributed_runtime import _write_config
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.model import Model
from jaxns.results import NestedSamplerResults
from jaxns.run_config import default_depth_condition, resolve_run_config
from jaxns.runtime.client import SupervisorClient
from jaxns.runtime.config import load_runtime_config
from jaxns.runtime.coordinator import _start_worker_process
from jaxns.runtime.protocol import MAX_HEADER_BYTES, decode_header, encode_header
from jaxns.sampling.covariance import DirectionContext
from jaxns.shrinkage.phantom import _sample_evidence_batches

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.requirement("REQ-002", "REQ-003", "REQ-018", "REQ-069", "REQ-093")
def test_documented_run_interfaces_and_owners():
    run_pattern = (ROOT / "docs/design/interface/run_pattern.py").read_text()
    assert "NestedSampler" in run_pattern and "DistributedNestedSampler" in run_pattern
    assert "pickle" in run_pattern and "trusted" in run_pattern
    modules = list((ROOT / "src/jaxns").rglob("*.py"))
    assert not [p for p in modules if re.search(r"(^v3_|_v3$)", p.stem)]
    owners = (ROOT / "docs/design/SOURCE_LAYOUT.md").read_text()
    for path in ("algorithm/", "sampling/", "shrinkage/"):
        assert path in owners
    for api in (NestedSampler.run, Model.sample_U, NestedSamplerResults.sample_evidence):
        assert "Args:" in inspect.getdoc(api)
        assert "Returns:" in inspect.getdoc(api)


@pytest.mark.requirement("REQ-032", "REQ-035", "REQ-043")
def test_worker_launch_and_protocol_contracts(tmp_path):
    header = encode_header("ping")
    assert decode_header(header)["command"] == "ping"
    with pytest.raises(ValueError, match="header"):
        decode_header(b" " * (MAX_HEADER_BYTES + 1))

    path = tmp_path / "pool.toml"
    _write_config(path)
    path.write_text(path.read_text().replace("[runtime]", "[runtime]\nprogram_cache_size = 2"))
    config = load_runtime_config(path)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    with patch("jaxns.runtime.coordinator.subprocess.Popen") as launch:
        _, log = _start_worker_process(config, config.workers[0], config.endpoint, "test")
        log.close()
    argv = launch.call_args.args[0]
    assert argv[argv.index("--program-cache-size") + 1] == "2"
    assert launch.call_args.kwargs["env"]["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    path.write_text(path.read_text().replace("cache_size = 2", "cache_size = 0"))
    with pytest.raises(ValueError, match="program_cache_size"):
        load_runtime_config(path)


@pytest.mark.requirement("REQ-039")
def test_worker_direction_groups_include_geometry_and_exclude_seed_identity():
    from dataclasses import replace

    request = _request(width=1)
    peak = DirectionContext(peak=jnp.array(2.0))
    tasks = (
        (1, replace(request, directions=peak, seed_ids=jnp.array([5]))),
        (2, replace(request, directions=peak, seed_ids=jnp.array([9]))),
        (3, replace(request, directions=DirectionContext(peak=jnp.array(3.0)))),
    )
    client = Mock(spec=SupervisorClient)
    SupervisorClient.submit_many(client, "test", tasks)
    first, second, third = client._submit_payloads.call_args.args[2]
    assert first == second and third != second


@pytest.mark.requirement("REQ-074", "REQ-100", "REQ-119", "REQ-122", "REQ-123")
def test_run_defaults_and_bounded_evidence_execution():
    config = resolve_run_config(
        execution="local", model=make_toy_model(), args=(), params=None,
        root_allocation_degree=None, max_samples=None, sampler=None, collect_phantom_samples=True,
        allocation_target="uniform", delta_K=None, initial_capacity=None, unlimited_samples=False,
    )
    assert config.root_allocation_degree == 30 * config.dimension
    assert config.sampler.num_slices == 5 * config.dimension
    assert config.replacement_width == min(config.root_allocation_degree, 10 * config.dimension)
    assert float(default_depth_condition().dlogZ) == pytest.approx(np.log1p(1e-3))
    assert UniDimSliceSampler(4)._with_periodic((True, False)).initialise_covariance(2) is None
    assert not {"seed_reuse_count", "reparent_count"} & set(NestedSamplerResults.__dataclass_fields__)
    # This host loop must finish each dispatched batch before allocating the next.
    tree = ast.parse(inspect.getsource(_sample_evidence_batches))
    assert any(
        ast.unparse(node.func) == "jax.block_until_ready"
        for loop in ast.walk(tree) if isinstance(loop, ast.For)
        for node in ast.walk(loop) if isinstance(node, ast.Call)
    )


@pytest.mark.requirement("REQ-124", "REQ-128", "REQ-129", "REQ-130", "REQ-131", "REQ-132",
                         "REQ-133", "REQ-134", "REQ-145")
def test_benchmark_report_uses_measured_paired_runs_and_separate_modes():
    from benchmarks.report import evidence_stats

    with (ROOT / "cicd/testing/data/spike_slab.csv").open() as stream:
        measured = list(csv.DictReader(stream))
    # Reproduce the four 8D Spike-Slab rows published in the #247 release report.
    for impl, rmse in (("current", (0.2783, 0.2756)), ("v2-pypi", (0.3053, 0.2794))):
        for enabled in (False, True):
            rows = [r for r in measured if r["implementation"] == impl
                    and r["phantoms"] == str(enabled)]
            assert [int(r["seed"]) for r in rows] == list(range(30))
            assert all(int(r["root_degree"]) == 240 and int(r["num_slices"]) == 40 for r in rows)
            assert all(float(r["dlogZ"]) == pytest.approx(np.log1p(1e-3)) for r in rows)
            assert all(int(r["likelihood_evaluations"]) > 0 and float(r["run_s"]) > 0 for r in rows)
            assert all(int(r["num_retained_phantoms"]) == 8 * enabled for r in rows)
            assert all((int(r["phantom_samples"]) > 0) == enabled for r in rows)
            if impl == "current":
                assert all((int(r["phantom_gate_active_blocks"]) > 0) == enabled for r in rows)
                expected = 0.2767
            else:
                expected = 0.2790 if enabled else 0.3033
            errors = np.array([float(r["log_Z_error"]) for r in rows])
            assert np.sqrt(np.mean(errors**2)) == pytest.approx(expected, abs=0.00005)
            stats = evidence_stats(
                np.array([float(r["mc_log_Z_error"]) for r in rows]),
                np.array([float(r["mc_log_Z_std"]) for r in rows]),
            )
            assert stats["rmse"] == pytest.approx(rmse[enabled], abs=0.00005)
    archive = (ROOT / "benchmarks/history.md").read_text()
    for plot in ("cornerplot", "diagnostics"):
        assert f"diagnostics/spike_slab_seed_16_{plot}.png" in archive


@pytest.mark.requirement("REQ-127", "REQ-128")
def test_standard_ridge_coverage_records_independent_trees():
    path = ROOT / "cicd/testing/data/ridge_coverage.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["seed"]) for r in rows] == list(range(30))
    for mode, count in (("classic", 21), ("classic_mc", 21), ("phantom", 13)):
        assert all(float(row[f"{mode}_sd"]) > 0 for row in rows)
        assert sum(abs(float(r[f"{mode}_log_z"])) <= 2 * float(r[f"{mode}_sd"])
                   for r in rows) == count
    assert all(0 <= float(row["peak_gap"]) and int(row["calls"]) > 0 for row in rows)

    # Compare complete matched cohorts. The release seed is a separate check
    # and cannot also contribute to the empirical coverage of the defaults.
    with path.with_name("ridge_defaults.csv").open() as stream:
        study = list(csv.DictReader(stream))
    for cycles, classic, mc in ((9, .888, .889), (18, .512, .512), (24, .503, .504),
                                (36, .406, .404), (72, .387, .387)):
        cohort = [r for r in study if r["phase"] == "validation" and int(r["num_cycles"]) == cycles]
        assert sorted(int(r["seed"]) for r in cohort) == list(range(100, 130))
        for field, expected in (("classic_log_z", classic), ("classic_mc_log_z", mc)):
            errors = np.array([float(r[field]) for r in cohort])
            assert np.sqrt(np.mean(errors**2)) == pytest.approx(expected, abs=0.0005)
    (standard,) = [r for r in study if r["phase"] == "standard"]
    sampler = ReflectionSampler()._resolve_dimension(DIMENSION)
    assert int(standard["seed"]) == 42
    assert int(standard["num_cycles"]) == sampler.num_cycles
    assert int(standard["num_bounces"]) == sampler.num_bounces
    assert float(standard["step_size"]) == sampler.step_size


@pytest.mark.requirement("REQ-138", "REQ-139", "REQ-140", "REQ-141", "REQ-142", "REQ-143",
                         "REQ-144", "REQ-146")
def test_ci_selects_review_release_and_demo_workflows():
    workflow = (ROOT / ".github/workflows/unittests.yml").read_text()
    assert "pytest -s cicd/tests --check-requirements" in workflow
    assert "pytest cicd/reviewer_autochecks" in workflow
    for version in ("3.10", "3.11", "3.12", "3.13", "3.14"):
        assert f'"{version}"' in workflow
    assert "github.head_ref == 'develop'" in workflow and "pytest cicd/system_tests" in workflow
    assert "pytest benchmarks" not in workflow
    for test in (ROOT / "cicd/system_tests").glob("test_*.py"):
        assert (ROOT / "docs/design/system_tests" / f"{test.stem[5:]}.md").is_file()
    demos = (ROOT / ".github/workflows/demos.yml").read_text()
    assert 'branches: [ "develop" ]' in demos
    assert "find cicd/demos -type f -name '*.py'" in demos
    for path in (ROOT / "cicd/demos").glob("*.py"):
        program = ast.parse(path.read_text())
        assert any(isinstance(n, ast.Assert) for n in ast.walk(program))
