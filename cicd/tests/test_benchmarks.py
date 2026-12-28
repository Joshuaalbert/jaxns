"""Check benchmark contracts without timing a CI runner."""

import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.problems import (
    MODE_AXES,
    PROBLEMS,
    _normal,
    posterior_error,
    problem,
)
from benchmarks.report import evidence_stats, read_runs, summarise
from benchmarks.run import (
    ALLOCATIONS,
    SAMPLERS,
    budgets,
    execution_metadata,
    main,
    make_runner,
)
from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.runtime.config import load_runtime_config


@pytest.mark.requirement("REQ-124", "REQ-145", "REQ-263")
@pytest.mark.parametrize("suite,options,n", [
    ("accuracy", [], 30),
    ("timing", [], 5),
    ("timing", ["--config", "benchmarks/cpu.toml"], 5),
])
def test_default_suites_select_the_same_difficult_targets(suite, options, n):
    argv = ["benchmarks.run", suite, "--output", "raw", "--revision", "test", *options]
    with patch("sys.argv", argv), patch("benchmarks.run.subprocess.run") as launch:
        main()
    assert launch.call_count == 12
    with patch("benchmarks.run.run_cell") as run, patch("benchmarks.run.subprocess.run") as child:
        for call in launch.call_args_list:
            command = call.args[0]
            assert command[1:3] == ["-m", "benchmarks.run"] and call.kwargs["check"]
            with patch("sys.argv", command[2:]):
                main()
        child.assert_not_called()
    assert [call.args[1:] for call in run.call_args_list] == list(
        itertools.product(PROBLEMS, ALLOCATIONS, SAMPLERS)
    )
    for call in run.call_args_list:
        args = call.args[0]
        assert args.suite == suite and args.seeds == n and args.start == 100
        assert args.target == (.2 if suite == "accuracy" else None)
        assert bool(args.config) == bool(options)
        assert args.output == Path("raw") and args.revision == "test"


@pytest.mark.requirement("REQ-145", "REQ-263")
def test_accuracy_shard_passes_nondefault_arguments_to_each_client():
    argv = [
        "benchmarks.run", "accuracy", "--problem", "weak", "--sampler", "reflection",
        "--plots", "--target", "0.35", "--start", "18", "--seeds", "2",
        "--output", "cohort 2", "--revision", "test",
    ]
    with patch("sys.argv", argv), patch("benchmarks.run.subprocess.run") as launch:
        main()
    assert launch.call_count == 2
    for call, allocation in zip(launch.call_args_list, ALLOCATIONS, strict=True):
        with patch("sys.argv", call.args[0][2:]), patch("benchmarks.run.run_cell") as run:
            main()
        settings, problem_name, policy, sampler = run.call_args.args
        assert (problem_name, policy, sampler) == ("weak", allocation, "reflection")
        assert settings.start == 18 and settings.seeds == 2
        assert settings.target == .35 and settings.plots and settings.output == Path("cohort 2")


@pytest.mark.requirement("REQ-124", "REQ-145", "REQ-263")
def test_benchmark_matrix_uses_runner_defaults_and_real_worker_configs():
    assert set(PROBLEMS) == {"ridge", "weak", "many"}
    assert set(ALLOCATIONS) == {"uniform", "evidence_improving"}
    assert set(SAMPLERS) == {"slice", "reflection"}
    for case in PROBLEMS:
        assert problem(case).model.U_ndims() == 18
    root = Path(__file__).resolve().parents[2] / "benchmarks"
    for name, platforms in (("cpu", ["cpu", "cpu"]), ("mixed", ["cpu", "gpu"])):
        config = load_runtime_config(root / f"{name}.toml")
        assert [w.platform for w in config.workers] == platforms
        assert all(w.batch_size == 1 for w in config.workers)
    model = problem("ridge").model
    for allocation, sampler, port in itertools.product(ALLOCATIONS, SAMPLERS, (None, 5555)):
        runner = make_runner(model, allocation, sampler, port)
        assert runner.allocation_target == allocation
        expected = UniDimSliceSampler(num_slices=90) if sampler == "slice" else None
        assert runner.sampler == expected
        assert runner.root_allocation_degree is None and runner.delta_K is None
        settings = budgets(runner, "distributed" if port else "local")
        assert settings["roots"] == 540 and settings["phantoms"] == 0
        assert settings["likelihood_batch_size"] is None
        assert settings["delta_K"] == 540
        assert settings["dlogZ"] == pytest.approx(np.log1p(1e-3))


@pytest.mark.requirement("REQ-132", "REQ-263")
def test_known_evidence_factors_and_mode_weights():
    # The priors are uniform. Each product and mixture preserves the unit integral.
    for mean, sigma in ((0.3, .065), (.7, .055), (.25, .045), (.75, .045), (.5, .07)):
        mass, _ = quad(lambda x, mu, s: np.exp(_normal(x, mu, s)), 0, 1, args=(mean, sigma))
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

    header = {"suite": "accuracy", "problem": "ridge", "mode": "local",
                  "sampler": "slice", "allocation": "uniform", "reference": 0., "target": .2}
    row = {"seed": 1, "log_z": .1, "sigma": .3, "evals": 40, "stop": 0, "posterior_error": .2, "peak_rss_kib": 10,
               "reached": True, "goal_evals": 80, "goal_stop": 0, "goal_log_z": -.2, "goal_sigma": .17}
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
    header = {"suite": "timing", "problem": "ridge", "mode": "local", "reference": 0.,
                  "start": 0, "seeds": 1, "cpu_affinity": [3]}
    row = {"seed": 0, "log_z": .1, "sigma": .3, "evals": 40, "stop": 0, "peak_rss_kib": 10, "seconds": 2.,
               "compile_s": 0., "worker_compile_s": 0., "posterior_error": .7}
    warm = {"warmup": dict(row, seconds=10., compile_s=4.)}
    paths = []
    for allocation, sampler in itertools.product(ALLOCATIONS, SAMPLERS):
        case = dict(header, allocation=allocation, sampler=sampler)
        path = tmp_path / f"{allocation}-{sampler}.jsonl"
        path.write_text("\n".join(map(json.dumps, (case, warm, row))))
        paths.append(path)
    for result in read_runs(paths):
        assert result["median_s"] == 2 and result["compile_s"] == 4
        assert result["posterior_rmse"] == .7 and result["rmse"] == .1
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


@pytest.mark.requirement("REQ-145", "REQ-263")
def test_report_keeps_accuracy_separate_and_pairs_runners(tmp_path):
    row = {"seed": 100, "log_z": .1, "sigma": .2, "evals": 40, "stop": 0, "peak_rss_kib": 10,
               "posterior_error": .4}
    timed = dict(row, seconds=2., compile_s=0., worker_compile_s=0.)
    goal = dict(row, reached=True, goal_evals=40, goal_stop=0, goal_log_z=.1, goal_sigma=.2)
    paths = []
    for allocation, sampler in itertools.product(ALLOCATIONS, SAMPLERS):
        header = {"problem": "ridge", "reference": 0., "start": 100, "cpu_affinity": [3],
                      "allocation": allocation, "sampler": sampler}
        accuracy = dict(header, suite="accuracy", mode="local", seeds=2, target=.2)
        path = tmp_path / f"accuracy-{allocation}-{sampler}.jsonl"
        path.write_text("\n".join(map(json.dumps, (accuracy, goal, dict(goal, seed=101)))))
        paths.append(path)
        for mode in ("local", "distributed"):
            timing = dict(header, suite="timing", mode=mode, seeds=1)
            path = tmp_path / f"timing-{mode}-{allocation}-{sampler}.jsonl"
            path.write_text("\n".join(map(json.dumps, (timing, {"warmup": timed}, timed))))
            paths.append(path)
    results = read_runs(paths)
    assert len(results) == 12
    assert all(r["n"] == (2 if r["suite"] == "accuracy" else 1) for r in results)
    # Internally consistent distributed seeds still have to match the local cohort.
    for path in tmp_path.glob("timing-distributed-*.jsonl"):
        header, warm, timed = map(json.loads, path.read_text().splitlines())
        header["start"] = timed["seed"] = 101
        path.write_text("\n".join(map(json.dumps, (header, warm, timed))))
    with pytest.raises(ValueError, match="Unmatched seeds"):
        read_runs(paths)


@pytest.mark.requirement("REQ-145")
def test_measurement_metadata_omits_machine_identifiers(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/private/output --xla_cpu_enable_fast_math=false")
    worker = {"worker_id": "private-node", "device": "GPU-private-uuid",
              "platform": "gpu", "batch_size": 16, "likelihood_batch_size": 8}
    header = execution_metadata([worker])
    assert "private" not in json.dumps(header)
    assert "host" not in header
    assert header["workers"] == [{"platform": "gpu", "batch_size": 16, "likelihood_batch_size": 8}]
    assert header["xla_flags"] == ["--xla_cpu_enable_fast_math=false"]
