"""Check benchmark contracts without timing a CI runner."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.problems import (
    ACCURACY_PROBLEMS,
    MODE_AXES,
    _normal,
    posterior_error,
    problem,
)
from benchmarks.report import evidence_stats, read_runs, summarise
from benchmarks.run import ALLOCATIONS, SAMPLERS, budgets, make_runner
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.runtime.config import load_runtime_config


@pytest.mark.requirement("REQ-124", "REQ-145", "REQ-263")
def test_benchmark_matrix_uses_runner_defaults_and_real_worker_configs():
    assert set(ACCURACY_PROBLEMS) == {"ridge", "weak", "many"}
    assert set(ALLOCATIONS) == {"uniform", "evidence_improving"}
    assert set(SAMPLERS) == {"slice", "reflection"}
    for case in ACCURACY_PROBLEMS:
        assert problem(case).model.U_ndims() == 18
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    for name, platforms in (("cpu", ["cpu", "cpu"]), ("mixed", ["cpu", "gpu"])):
        config = load_runtime_config(root / f"{name}.toml")
        assert [w.platform for w in config.workers] == platforms
        assert all(w.batch_size == 1 for w in config.workers)
    model = problem("cheap").model
    for allocation, sampler, port in itertools.product(ALLOCATIONS, SAMPLERS, (None, 5555)):
        runner = make_runner(model, allocation, sampler, port)
        assert runner.allocation_target == allocation
        assert runner.sampler == (None if sampler == "slice" else ReflectionSampler())
        assert runner.root_allocation_degree is None and runner.delta_K is None
        settings = budgets(runner, "distributed" if port else "local")
        assert settings["roots"] == 180 and settings["phantoms"] == 0
        assert settings["width"] == (None if port else 60)
        assert settings["delta_K"] == (180 if port or allocation == "uniform" else 60)
        assert settings["dlogZ"] == pytest.approx(np.log1p(1e-3))


@pytest.mark.requirement("REQ-132", "REQ-263")
def test_known_evidence_factors_and_mode_weights():
    # The priors are uniform. Each product and mixture preserves the unit integral.
    for mean, sigma in ((0.3, .065), (.7, .055), (.25, .045), (.75, .045), (.5, .07), (.5, .12)):
        mass, _ = quad(lambda x: np.exp(_normal(x, mean, sigma)), 0, 1)
        assert mass == pytest.approx(1.0, abs=1e-10)
    x = np.array([[0.3] * 18, [0.7] * 18])
    assert posterior_error("weak", x, np.log([.95, .05])) == pytest.approx(0., abs=1e-12)
    assert posterior_error("weak", x[:1], np.zeros(1)) == pytest.approx(-.05)
    modes = np.array(list(itertools.product((.25, .75), repeat=MODE_AXES)))
    assert posterior_error("many", modes, np.zeros(len(modes))) == pytest.approx(0.)
    assert posterior_error("many", modes[:1], np.zeros(1)) == pytest.approx(255 / 256)
    assert posterior_error("ridge", np.zeros((1, 18)), np.zeros(1)) == pytest.approx(1.)


@pytest.mark.requirement("REQ-128", "REQ-129", "REQ-263")
def test_benchmark_costs_include_default_work_and_flag_missed_precision():
    stats = evidence_stats(np.array([-1., 3.]), np.array([1., 1.]))
    assert stats["bias"] == 1 and stats["rmse"] == pytest.approx(np.sqrt(5))
    assert stats["coverage_2sigma"] == .5
    with pytest.raises(ValueError, match="uncertainties"):
        evidence_stats(np.array([1.]), np.array([0.]))

    header = dict(problem="ridge", mode="local", sampler="slice", allocation="uniform",
                  reference=0., target=.2)
    row = dict(seed=1, log_z=.1, sigma=.3, evals=40, stop=0, posterior_error=.2, peak_rss_kib=10,
               reached=True, goal_evals=80, goal_stop=0, goal_log_z=-.2, goal_sigma=.17)
    complete = summarise(header, [row], [])
    assert complete["evals_to_target"] == 80
    assert complete["goal_rmse"] == pytest.approx(.2)
    stopped = dict(row, seed=2, reached=False, goal_evals=100, goal_stop=1, goal_sigma=.25)
    incomplete = summarise(header, [row, stopped], [])
    assert incomplete["reached"] == 1 and incomplete["mean_spent_evals"] == 90
    assert incomplete["evals_to_target"] is None and incomplete["goal_rmse"] is None
    with pytest.raises(ValueError, match="entire default run"):
        summarise(header, [dict(row, goal_evals=30)], [])


@pytest.mark.requirement("REQ-124", "REQ-145", "REQ-146", "REQ-263")
def test_timing_requires_paired_seeds_and_excludes_compilation(tmp_path):
    header = dict(problem="cheap", mode="local", reference=0., start=0, seeds=1, cpu_affinity=[3])
    row = dict(seed=0, log_z=.1, sigma=.3, evals=40, stop=0, peak_rss_kib=10, seconds=2.,
               compile_s=0., worker_compile_s=0.)
    warm = {"warmup": dict(row, seconds=10., compile_s=4.)}
    paths = []
    for allocation, sampler in itertools.product(ALLOCATIONS, SAMPLERS):
        case = dict(header, allocation=allocation, sampler=sampler)
        path = tmp_path / f"{allocation}-{sampler}.jsonl"
        path.write_text("\n".join(map(json.dumps, (case, warm, row))))
        paths.append(path)
    assert all(r["median_s"] == 2 and r["compile_s"] == 4 for r in read_runs(paths))
    with pytest.raises(ValueError, match="Missing"):
        read_runs(paths[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        read_runs(paths + paths[:1])
    with pytest.raises(ValueError, match="compilation-free"):
        summarise(case, [dict(row, worker_compile_s=1.)], [warm["warmup"]])
    path.write_text("\n".join(map(json.dumps, (dict(case, start=1), warm, dict(row, seed=1)))))
    with pytest.raises(ValueError, match="Unmatched"):
        read_runs(paths)
    path.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="incomplete"):
        read_runs(paths)
