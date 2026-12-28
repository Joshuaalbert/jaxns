"""Check the pulsar example without running a full inference or timing CI."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pulsar import analyse, check, prepare, run, viewer
from benchmarks.pulsar.analyse import select
from benchmarks.pulsar.check import estimate, residual
from benchmarks.pulsar.integrate import solve, start
from benchmarks.pulsar.model import log_likelihood, prior_model
from benchmarks.pulsar.reference import derivatives
from benchmarks.pulsar.run import usage
from benchmarks.pulsar.system import (
    BASE,
    CENT,
    DIM,
    ERRORS,
    FIRST,
    SCALE,
    TIMES,
    TRAIN,
    TRUTH,
    F,
    convert,
)
from benchmarks.pulsar.timing import (
    Campaign,
    approximate,
    direct_log_likelihood,
    load,
    predict,
)
from benchmarks.pulsar.viewer import physical, quant
from jaxns.model import Model


@pytest.mark.requirement("REQ-265", "REQ-145")
@pytest.mark.parametrize("command", [prepare.main, run.main, check.main, analyse.main])
def test_walkthrough_commands_explain_usage(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["example", "--help"])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.requirement("REQ-265")
def test_three_body_force_matches_differentiated_hamiltonian(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("This integration check requires a C++17 compiler.")
    lib = tmp_path / "force.so"
    source = Path(__file__).resolve().parents[2] / "benchmarks/pulsar/force.cpp"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", str(source), "-o", str(lib)],
        check=True,
    )
    for q in (BASE, convert(CENT)):
        mass, initial = start(q)
        track, actual = solve(q, np.array([-100.0, 0.0, 100.0]), h=20.0, library_path=lib)
        expected = derivatives(initial, mass)
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-34)
        np.testing.assert_allclose(track[1, 5:14], initial[:9])
        assert track[0, 0] > track[1, 0] == 0 > track[2, 0]
        np.testing.assert_allclose(np.linalg.norm(track[:, 14:23].reshape(-1, 3), axis=1), 1)
    np.testing.assert_allclose(convert(TRUTH), BASE)
    np.testing.assert_allclose(physical(TRUTH)[[2, 3, 9, 14, 17]], [1.0e4, 5400, 3, 0.7, 100])


@pytest.mark.requirement("REQ-265", "REQ-150")
def test_fit_excludes_future_visits_and_sums_one_shared_count(tmp_path):
    rng = np.random.default_rng(487)
    base = np.zeros((TRAIN, 5))
    base[:, 3] = np.deg2rad(48.0)
    rotation = np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
    coeff = rng.normal(size=(DIM + 1, TRAIN * 5)) * 1e-6
    data = Campaign(
        rotation, base, coeff, np.array([0]), np.array([1]), np.zeros(TRAIN), np.zeros_like(base)
    )
    w = rng.normal(size=DIM)
    z = w @ rotation
    prediction = predict(CENT + SCALE * z, approximate(z, data), data.schedule)
    observed = np.full((len(TIMES), 5), np.nan)
    observed[:TRAIN] = prediction + ERRORS * rng.normal(size=prediction.shape)
    observed[FIRST:TRAIN, :3] -= 42
    path = tmp_path / "trial.npz"
    np.savez(
        path,
        rotation=rotation,
        base=base,
        coeff=coeff,
        ii=data.ii,
        jj=data.jj,
        schedule=np.zeros(len(TIMES)),
        observed=observed,
    )
    data = load(path)
    assert data.observed.shape == (48, 5)
    assert Model(prior_model).U_ndims(args=(data,)) == DIM == 29
    ll, gap = direct_log_likelihood(prediction, observed)
    assert gap == 42
    value, grad = jax.jit(jax.value_and_grad(log_likelihood))(jnp.asarray(w), data)
    np.testing.assert_allclose(value, ll, atol=1e-6, rtol=0)
    assert np.all(np.isfinite(grad))
    # The independent calculation also includes the standard normal prior.
    r = residual(z, data, gap)[0]
    norm = -TRAIN * np.log(np.sqrt(2 * np.pi) * ERRORS).sum()
    np.testing.assert_allclose(norm - 0.5 * (r @ r - z @ z), ll)
    # Relabelling all of B by one integer leaves the likelihood unchanged.
    changed = data.observed.copy()
    changed[FIRST:, :3] += 1
    np.testing.assert_allclose(log_likelihood(w, data._replace(observed=changed)), ll)
    changed[FIRST, 0] -= 1
    assert log_likelihood(w, data._replace(observed=changed)) < ll - 100


@pytest.mark.requirement("REQ-265")
def test_weighted_replay_and_evidence():
    weights = np.array([0.05, 0.90, 0.05])
    np.testing.assert_array_equal(np.bincount(select(np.log(weights), 100)), [5, 90, 5])
    assert quant(np.array([0.0, 1.0, 2.0]), weights)[2] == pytest.approx(1.0)
    logz, ess = estimate(np.log(weights) + 1000.0)
    assert logz == pytest.approx(1000 - np.log(3))
    assert ess == pytest.approx(1 / (weights @ weights))


@pytest.mark.requirement("REQ-265")
def test_forecast_wraps_phase_and_embeds_joint_weights_offline(tmp_path):
    weights = np.array([0.9, 0.1])
    # Both predictions are just either side of the same pulse. A linear
    # average would put the phase far from it.
    phase = np.broadcast_to(np.array([0.99, 0.01])[:, None, None], (2, 9, 3))
    with patch.object(viewer, "render", return_value={"orbit": ""}):
        viewer.export(
            tmp_path,
            np.stack([TRUTH, CENT]),
            weights,
            np.arange(2),
            np.zeros(2),
            phase,
            np.zeros((9, 3)),
        )
    table = np.loadtxt(tmp_path / "holdout.csv", delimiter=",", skiprows=1)
    assert table.shape == (27, 5)
    np.testing.assert_allclose(table[:, 2] * F / 1000, -0.008, atol=1e-5)
    html = (tmp_path / "pulsar.html").read_text(encoding="utf-8")
    assert "__PAIR__" not in html and "__VIEWER__" not in html
    data = json.loads(html.split('id="pairData">')[1].split("</script>")[0])
    np.testing.assert_array_equal(data["w"], weights)
    assert len(data["cols"]) == DIM and len(data["forecast"]) == 27


@pytest.mark.requirement("REQ-265", "REQ-145")
def test_worker_counters_exclude_machine_identity_and_previous_jobs():
    worker = {
        "worker_id": "private-node/cpu-0",
        "platform": "cpu",
        "process_id": 771,
        "node_id": "private",
        "batch_size": 4,
        "likelihood_batch_size": 1,
        "compile_s": 10.0,
        "execution_s": 20.0,
        "elapsed_s": 31.0,
        "assignment_s": 32.0,
        "assignments": 4,
        "partial_results": 1,
        "refilled_lanes": 3,
        "capabilities": {"hostname": "private"},
    }
    before = {"process_id": 884, "coordination_s": 3.0, "workers": [worker]}
    after = {
        "process_id": 884,
        "coordination_s": 3.5,
        "workers": [dict(worker, assignments=11, refilled_lanes=8, execution_s=42.0)],
    }
    delta = usage(before, after)
    assert delta["coordination_s"] == 0.5
    (row,) = delta["workers"]
    assert row["assignments"] == 7 and row["refilled_lanes"] == 5
    assert row["execution_s"] == 22.0 and row["compile_s"] == 0.0
    assert row["likelihood_batch_size"] == 1
    assert "private" not in json.dumps(delta) and "process_id" not in json.dumps(delta)
    after["workers"][0]["process_id"] += 1
    with pytest.raises(RuntimeError, match="restarted"):
        usage(before, after)
