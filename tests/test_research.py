import numpy as np
import pandas as pd
import pytest
from gs_dcr.data import synthetic, Panel, portfolio_weights, price_panel
from gs_dcr.engines import variance_path, pot
from gs_dcr.calibration import GRID, quantiles, integrate, Tracker
from gs_dcr.crypto import couple
from gs_dcr.run import run
from gs_dcr.evaluate import scores, coverage, holm, block_indices
from gs_dcr.comparators import hmm_probability
from gs_dcr.inference import mcs


@pytest.mark.parametrize("engine", ["hs", "fhs", "dcc", "g1"])
def test_predict_before_observe_even_on_refit(engine):
    panel = synthetic(n=230)
    altered = Panel(panel.returns.copy(), panel.features, panel.event.copy())
    altered.returns.iloc[201:] = 0.07
    altered.event[:] = "unused label"
    weights = np.full((4, panel.returns.shape[1], 1), 1 / panel.returns.shape[1])

    def forecasts(frame):
        df, _ = run(
            frame, 198, 202, engine, 11, 128, 3, engine == "g1", (["equal"], weights)
        )
        return df.drop(columns=["loss", "event"])

    pd.testing.assert_frame_equal(forecasts(panel), forecasts(altered))


def test_features_are_known_at_forecast_origin(tmp_path):
    data = pd.DataFrame(
        {
            "Date": pd.date_range("2005-01-01", periods=6),
            "A": [1, 2, 3, 4, 5, 6],
            "B": [2, 3, 4, 5, 6, 7],
            "^VIX": [10, 11, 12, 13, 14, 15],
        }
    )
    p = tmp_path / "prices.csv"
    data.to_csv(p, index=False)
    a = price_panel(p, ["A", "B"])
    data.loc[3:, ["A", "^VIX"]] = 100
    data.to_csv(p, index=False)
    b = price_panel(p, ["A", "B"])
    np.testing.assert_array_equal(a.features[:3], b.features[:3])
    assert a.returns.iloc[2, 0] != b.returns.iloc[2, 0]
    data.loc[3, "A"] = np.nan
    data.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Missing"):
        price_panel(p, ["A", "B"])


def test_weights_use_full_covariance():
    panel = synthetic(n=200)
    history = panel.returns.to_numpy()
    names, weights = portfolio_weights(history, list(panel.returns))
    w = weights[:, names.index("erc")]
    cov = np.cov(history[-126:].T) + np.eye(len(w)) * 1e-10
    rc = w * (cov @ w)
    np.testing.assert_allclose(rc, rc.mean(), rtol=2e-5)
    ls = weights[:, names.index("momentum")]
    assert abs(ls).sum() == pytest.approx(1)
    assert ls.sum() == pytest.approx(0)


def test_variance_recursion_and_es_integral():
    np.testing.assert_allclose(
        variance_path(np.array([4.0, 1.0]), 1.0, 0.1, 0.8), [1.0, 1.3, 1.24]
    )
    assert np.allclose(integrate(GRID[None], np.ones(1)), (1 + GRID) / 2)
    pool = np.arange(101)[:, None] * np.array([1.0, 2.0])
    q = quantiles(pool, np.array([[0.5, 0.9], [0.95, 0.99]]))
    np.testing.assert_allclose(q, [[50, 90], [190, 198]])
    v, e = pot(np.random.default_rng(40).normal(size=(1000, 3)), GRID)
    assert np.all(e > v) and np.all(np.diff(v) >= 0)


def test_gate_feedback_arrives_next_step_and_quantiles_do_not_cross():
    rng = np.random.default_rng(12)
    samples = np.sort(rng.normal(size=(512, 1)), axis=0)
    raw = quantiles(samples, GRID[None])
    state = Tracker(1, "gate")
    before = state.forecast(raw, samples)
    for _ in range(3):
        q = state.forecast(raw, samples)
        state.update(np.array([20.0]), q, np.ones(1), samples)
    assert np.all(before == raw) and np.all(state.rate > 0.08)
    state.buffer[0, 0] = 10
    assert np.all(np.diff(state.forecast(raw, samples)) >= 0)


def test_t_copula_preserves_margins():
    rng = np.random.default_rng(11)
    marg = rng.normal(size=(500, 2))
    pit = np.tile(np.linspace(0.01, 0.99, 50)[:, None], (1, 2))
    joint = couple(marg, pit, rng)
    np.testing.assert_array_equal(np.sort(joint, axis=0), np.sort(marg, axis=0))
    assert np.corrcoef(joint.T)[0, 1] > 0.8


def test_metrics_and_window_bootstrap():
    d = pd.DataFrame(
        dict(var=[1.0, 1.0], es=[2.0, 2.0], loss=[0.0, 3.0], level=[0.5, 0.5])
    )
    s = scores(d)
    np.testing.assert_allclose(s["tail_ratio"], [0, 1.5])
    assert s["fz0"].mean() == pytest.approx(0.5 + np.log(2))
    assert s["log_step"][0] == pytest.approx(np.log(0.95))
    h = coverage(np.zeros(50), 0.01)
    assert 0 <= h["uc_p"] <= 1 and np.isnan(h["ind_p"])
    draws = block_indices([np.arange(3), np.arange(3, 6)], 4, 2)
    assert (draws[:, :3] < 3).all() and (draws[:, 3:] >= 3).all()
    np.testing.assert_allclose(holm([0.1, 0.01]), [0.1, 0.02])


def test_regime_filter_is_causal_and_mcs_handles_ties():
    a = np.random.default_rng(1).normal(size=250)
    b = a.copy()
    b[200:] += 3
    np.testing.assert_array_equal(hmm_probability(a)[:201], hmm_probability(b)[:201])
    matrix = np.ones((30, 2))
    assert all(row["in_set_90"] for row in mcs(matrix, np.ones((40, 2)), ["a", "b"]))


def test_comparative_e_equal_forecasts_and_signature_order():
    from gs_dcr.evaluate import comparative_e, signature_mean

    d = pd.DataFrame(dict(var=[0.01, 0.02], es=[0.016, 0.03], loss=[-0.3, 0.1]))
    fwd, rev = comparative_e(d, d)
    np.testing.assert_array_equal(fwd, [0, 0])
    np.testing.assert_array_equal(rev, [0, 0])
    walk = np.array([[1.0, 0], [0, 1], [0, 0], [0, 0], [0, 0]])
    shuffled = walk[[1, 0, 2, 3, 4]]
    mask = np.ones(5, bool)
    assert not np.allclose(signature_mean(walk, mask), signature_mean(shuffled, mask))


def test_minute_variation_is_invariant_to_later_ticks(tmp_path):
    import zipfile
    from gs_dcr.realized import minute_variation

    def archive(prices):
        times = pd.date_range("2025-10-01", periods=len(prices), freq="min")
        lines = [f"{t.value // 1000},0,0,0,{p}" for t, p in zip(times, prices)]
        for symbol in ["A", "B"]:
            with zipfile.ZipFile(tmp_path / f"{symbol}-1m-2025-10.zip", "w") as z:
                z.writestr("ticks.csv", "\n".join(lines))

    prices = np.arange(100.0, 106.0)
    archive(prices)
    a = minute_variation(tmp_path, ["A", "B"], 2)
    assert a.iloc[1] == pytest.approx((102 / 101 - 1) ** 2 + (103 / 102 - 1) ** 2)
    prices[4:] *= 2
    archive(prices)
    b = minute_variation(tmp_path, ["A", "B"], 2)
    np.testing.assert_equal(a.iloc[:2].to_numpy(), b.iloc[:2].to_numpy())
