import numpy as np
import torch
from gs_dcr.allocation import allocate
from gs_dcr.diffusion import SelectiveSSM


def test_scenario_cvar_budget_and_cash():
    draws = np.tile([[-0.04, -0.02]], [1000, 1])
    weights, cvar = allocate(draws, np.array([0.01, 0.002]), additive=0.01, budget=0.01)
    np.testing.assert_allclose(weights, [0.2, 0], atol=1e-7)
    np.testing.assert_allclose(cvar, 0.01, atol=1e-7)
    cash, risk = allocate(draws, np.array([-0.01, -0.01]), 0)
    np.testing.assert_array_equal(cash, [0, 0])
    assert risk == 0


def test_selective_scan_future_token_does_not_change_prefix():
    torch.manual_seed(61)
    model = SelectiveSSM(6, 7)
    x = torch.randn(3, 15)
    other = x.clone()
    other[:, 4:6] += 7
    with torch.no_grad():
        a, b = model(x), model(other)
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_missing_close_excludes_both_adjacent_returns(tmp_path):
    import pandas as pd
    from gs_dcr.data import price_panel

    idx = pd.bdate_range("2020-01-02", periods=5)
    path = tmp_path / "quotes.csv"
    pd.DataFrame(
        {"a": [100, 110, np.nan, 990, 1089], "b": [10, 11, 12, 13, 14]}, index=idx
    ).to_csv(path)
    r = price_panel(path, ["a", "b"], "", skip_incomplete=True).returns
    assert r.index.tolist() == [idx[1], idx[4]]
    np.testing.assert_allclose(r.a, [0.1, 0.1])


def test_selective_scan_large_decay_has_finite_gradients():
    model = SelectiveSSM(12, 13)
    with torch.no_grad():
        model.log_a.fill_(np.log(2.0))
        model.select.bias[:8].fill_(4.0)
    x = torch.randn(4, 27, requires_grad=True)
    output = model(x)
    output.square().sum().backward()
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(param.grad).all() for param in model.parameters())


def test_optional_simd_samplers_match_torch():
    import os
    import pytest
    from gs_dcr.data import synthetic
    from gs_dcr.diffusion import Diffusion
    from gs_dcr.native_dit import NativeDiT
    from gs_dcr.native_ssm import NativeSSM

    if not all(os.getenv(k) for k in ["GSDCR_DIT_LIBRARY", "GSDCR_SSM_LIBRARY"]):
        pytest.skip("Optional AVX-512 kernels were not supplied")
    p = synthetic(n=160)
    for backbone in ["dit", "mamba"]:
        model = (
            NativeSSM(41, os.environ["GSDCR_SSM_LIBRARY"])
            if backbone == "mamba"
            else Diffusion(41, backbone)
        )
        model.fit(p.returns.to_numpy()[:150], p.features[:150])
        sampler = (
            model
            if backbone == "mamba"
            else NativeDiT(model, os.environ["GSDCR_DIT_LIBRARY"])
        )
        for n in [1, 17, 99]:
            reference = Diffusion.sample(
                model, n, p.features[150], np.random.default_rng(311)
            )
            other = sampler.sample(n, p.features[150], np.random.default_rng(311))
            np.testing.assert_allclose(other, reference, atol=3e-7, rtol=2e-5)


def test_nonpositive_es_abstains_and_has_no_full_window_h1_pvalue():
    import pandas as pd
    from gs_dcr.evaluate import hypotheses, scores

    def frame(es):
        f = pd.DataFrame(
            dict(
                date=pd.date_range("2020", periods=len(es)),
                loss=0.01,
                var=-0.02,
                es=es,
                event="shock",
                level=0.975,
            )
        )
        return f.assign(**scores(f))

    bad = frame([-0.01, 0.02, 0.02, 0.02])
    valid = frame([0.02] * 4)
    h1, _, comparison = hypotheses(
        {"g1-gate": bad, "fhs-pot": valid, "g1-experts": valid}, []
    )
    assert all(np.isnan(row["p_holm"]) and row["scored_days"] == 3 for row in h1)
    assert all(
        np.isfinite(row["candidate_log_e_end"]) and row["scored_days"] == 3
        for row in comparison
    )
