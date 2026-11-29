import numpy as np
import pandas as pd
from gs_dcr.vintages import asof_last
from gs_dcr.extension import DailyKronos


def test_weekly_revision_expiry_and_future_observation():
    d = pd.DataFrame(
        [
            ("2020-01-02", "2020-01-03", None, 1.0),
            ("2020-01-09", "2020-01-11", "2020-01-14", 2.0),
            ("2020-01-09", "2020-01-15", "2020-01-16", 3.0),
            ("2020-01-19", "2020-01-11", None, 4.0),
        ],
        columns=[
            "period_start_date",
            "realtime_start_date",
            "realtime_end_date",
            "value",
        ],
    )
    days = [
        "2020-01-02",
        "2020-01-03",
        "2020-01-12",
        "2020-01-15",
        "2020-01-18",
        "2020-01-19",
    ]
    values = [v for v, _, _ in asof_last(d, days)]
    np.testing.assert_allclose(values, [np.nan, 1, 2, 3, 1, 4], equal_nan=True)
    revised = d.copy()
    revised.loc[2, "value"] = 50.0
    assert asof_last(d, days)[1:3] == asof_last(revised, days)[1:3]


def test_kronos_copula_uses_old_pits_and_untouched_marginals():
    rng = np.random.default_rng(9)
    forecasts = rng.normal(size=(35, 128, 3))
    actual = rng.normal(size=(32, 3))
    ka = DailyKronos(forecasts, actual)
    altered = forecasts.copy()
    altered[33:] += 99.0
    kb = DailyKronos(altered, actual)
    a, b = (model.sample(128, None, np.random.default_rng(7)) for model in [ka, kb])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.sort(a, axis=0), np.sort(forecasts[32], axis=0))
    ka.observe(np.array([0.0, 1.0, 2.0]))
    assert ka.index == 33 and len(ka.pit) == 33
