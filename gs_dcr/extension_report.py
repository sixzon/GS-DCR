"""Validate completed extension runs; compare only paired out-of-sample dates."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .evaluate import scores, summarize, block_indices, quality

CONFIG = [
    ("primary", "main", "g1"),
    ("dit", "dit_full_seed{seed}", "g1dit"),
    ("pretrain", "extended_pretrain{seed}", "g1"),
    ("macro", "extended_macro{seed}", "g1"),
    ("combined", "extended_combined{seed}", "g1"),
    ("dit_combined", "extended_dit{seed}", "g1dit"),
    ("kronos", "extended_kronos{seed}", "kronos"),
    ("matched_g1", "extended_kronos{seed}", "g1"),
    ("matched_fhs", "extended_kronos{seed}", "fhs"),
]


def report(root, out):
    macro = pd.read_parquet("data/extension/macro_asof.parquet")
    complete = macro.filter(like="_available").all(axis=1)
    rows, quality_rows, audit, paired = [], [], [], []
    primary = {}
    for key, template, engine in CONFIG:
        for seed in (11, 29, 47):
            folder = root / template.format(seed=seed)
            file = folder / f"{engine}-{seed}.parquet"
            m = json.loads((folder / "manifest.json").read_text())
            frame = pd.read_parquet(file)
            dates = frame[["date", "event"]].drop_duplicates()
            assert len(dates) == m["test_days"] and dates.date.is_monotonic_increasing
            assert not frame.duplicated(["date", "portfolio", "mode", "level"]).any()
            assert np.isfinite(frame[["es", "var", "loss"]]).all().all()
            assert (frame.es + 1e-12 >= frame["var"]).all()
            assert (
                frame.groupby(["portfolio", "mode", "level"])
                .size()
                .eq(len(dates))
                .all()
            )
            assert frame.portfolio.nunique() == 5 and set(frame.level) == {
                0.95,
                0.975,
                0.99,
            }
            audit.append(
                dict(
                    experiment=key,
                    seed=seed,
                    days=len(dates),
                    rows=len(frame),
                    source=str(file),
                )
            )
            quality_rows.extend(
                dict(experiment=key, seed=seed, **r)
                for r in quality(folder, file.stem, dates.date, dates.event.to_numpy())
            )
            frame = frame.assign(**scores(frame))
            for (port, mode, level), g in frame.groupby(
                ["portfolio", "mode", "level"], sort=False
            ):
                for window, part, continuous in [
                    ("all", g, True),
                    ("stress", g[g.event != "normal"], False),
                    ("all_five_available", g[g.date.map(complete)], True),
                ]:
                    if not len(part):
                        continue
                    rows.append(
                        dict(
                            experiment=key,
                            portfolio=port,
                            mode=mode,
                            level=level,
                            seed=seed,
                            window=window,
                            **summarize(part, level, continuous),
                        )
                    )
                if port == "equal" and mode == "gate" and level == 0.975 and seed == 11:
                    primary[key] = g.set_index("date")
    for name, control in [
        ("pretrain", "primary"),
        ("macro", "primary"),
        ("combined", "primary"),
        ("dit_combined", "dit"),
        ("kronos", "matched_g1"),
        ("kronos", "matched_fhs"),
    ]:
        a, b = primary[name], primary[control]
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a.loss, b.loss, atol=1e-12, rtol=0)
        for window, mask in [
            ("all", np.ones(len(a), bool)),
            ("stress", a.event != "normal"),
        ]:
            g = a.loc[mask]
            if g.empty:
                continue
            delta = (g.fz0 - b.loc[g.index].fz0).to_numpy()
            groups = (
                [np.arange(len(g))]
                if window == "all"
                else [
                    np.flatnonzero(g.event.to_numpy() == ev) for ev in g.event.unique()
                ]
            )
            idx = block_indices(groups, repeats=1999, length=10)
            lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
            paired.append(
                dict(
                    candidate=name,
                    control=control,
                    window=window,
                    days=len(g),
                    fz0_delta=delta.mean(),
                    low=lo,
                    high=hi,
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    for name, d in [
        ("summary", rows),
        ("quality", quality_rows),
        ("audit", audit),
        ("paired", paired),
    ]:
        pd.DataFrame(d).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/extensions"))
    a = p.parse_args()
    report(a.results, a.out)
