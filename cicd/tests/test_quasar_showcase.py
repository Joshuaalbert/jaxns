"""Check the normalized science and repeatable requests without timing a CI host."""

import sys

import jax
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from benchmarks import quasar_cost
from showcase.quasar import reference, run, viewer
from showcase.quasar.model import SCALES, SIGMA, TAU, TRUE_LAG, TRUE_TREND, observations

pytestmark = pytest.mark.requirement("REQ-266")


@pytest.mark.parametrize("command", [run.main, reference.main, viewer.main, quasar_cost.main])
def test_command_help(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["example", "--help"])
    with pytest.raises(SystemExit) as exc:
        command()
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.requirement("REQ-145")
def test_benchmark_starts_at_the_normalized_injection_with_reproducible_keys():
    session, requests = quasar_cost.prepare(12)
    t, y, noise, design = session.args
    times = np.r_[t, t - TRUE_LAG]
    cov = SIGMA**2 * np.exp(-np.abs(times[:, None] - times) / TAU) + np.diag(noise**2)
    log_l = multivariate_normal.logpdf(y, mean=design @ TRUE_TREND, cov=cov)
    assert session.model.U_ndims(args=session.args) == 4
    assert len(requests) == 160
    actual = np.concatenate([r.keys for r in requests])
    np.testing.assert_array_equal(actual, jax.random.split(jax.random.PRNGKey(222), 160))
    # Inverting the uniform prior through the float32 cube rounds the 23.5-day lag.
    assert requests[0].seed_points.log_L0[0] == pytest.approx(log_l, abs=2e-4)
    assert all(r.log_L_constraints[0] == r.seed_points.log_L0[0] - 8 for r in requests)


def test_filter_matches_dense_trend_marginalization_even_for_coincident_times():
    obs = observations(24)
    t, y, noise, design = obs
    # A Gaussian prior on a linear trend adds a rank-three covariance term.
    columns = design * SCALES
    extra = np.diag(noise**2) + columns @ columns.T
    lags = np.array([-60.0, -23.5, 0.0, 23.5, 60.0])
    dense = []
    for lag in lags:
        times = np.r_[t, t - lag]
        cov = SIGMA**2 * np.exp(-np.abs(times[:, None] - times) / TAU) + extra
        dense.append(multivariate_normal.logpdf(y, cov=cov))
    actual = reference.integrated_log_likelihood(lags, obs)
    np.testing.assert_allclose(actual, dense, rtol=0, atol=1e-9)


def test_uniform_delay_integral_and_posterior_scale():
    result = reference.reference(32, 16384)
    assert result["log_z"] == pytest.approx(60.34876, abs=2e-5)
    assert result["delay_days"] == pytest.approx(22.39255, abs=2e-5)
    assert result["sd_days"] == pytest.approx(2.98824, abs=2e-5)
    with pytest.raises(ValueError, match="eight visits"):
        observations(4)


def test_viewer_uses_fitted_weights_and_trend_offline(tmp_path, monkeypatch):
    fit = tmp_path / "draws.npz"
    np.savez(
        fit, visits=32, delay=[20.0, 24.0], weight=[0.25, 0.75], trend=[[0, 0, 0], [0.2, 0, 0]]
    )
    data = viewer.display_data(fit, cells=512)
    assert data["mean"] == 23.0
    np.testing.assert_allclose(data["offset"], 0.15)
    assert np.dot(data["hist"], np.diff(data["edges"])) == pytest.approx(1.0)
    monkeypatch.setattr(sys, "argv", ["viewer", str(fit), "--cells", "512"])
    viewer.main()
    html = fit.with_suffix(".html").read_text()
    assert "__CURVES__" not in html and "https://" not in html
    assert '"mean":23.0' in html
