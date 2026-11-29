"""Audit the requested run matrix from forecast files and aggregate matched predictions."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from functools import lru_cache
from .data import price_panel
from .evaluate import scores, block_indices, summarize, quality, hypotheses

ROOT = Path("results")
OUT = ROOT / "completion"
SEEDS = (11, 29, 47)
LEVELS = {0.95, 0.975, 0.99}
PORTS = {"equal", "erc", "60_40", "dirichlet", "momentum"}
GEN = {"raw", "gate", "var_only", "aci", "experts"}


def expected():
    for seed in SEEDS:
        for exp in [
            "etf24",
            "cross_long",
            "cross_dxy",
            "cross_wti",
            "crypto15",
            "crypto60",
            "etf_realized",
        ]:
            crypto = exp.startswith("crypto")
            engines = (
                ["g1", "fhs"]
                if crypto or exp == "etf_realized"
                else ["hs", "fhs", "dcc", "g1"]
            )
            if crypto:
                engines += ["kronos"]
            if crypto or exp == "etf_realized":
                engines += ["realized"]
            for e in engines:
                if e in ("hs", "realized") and seed != 11:
                    continue
                yield (
                    exp,
                    OUT / exp / f"{e}-{seed}.parquet",
                    {"equal"} if crypto else PORTS,
                )
        for family in ["mlp", "dit", "kronos"]:
            e = {"mlp": "g1", "dit": "g1dit", "kronos": "kronos"}[family]
            if family != "kronos":
                exp = family + "_matched"
                yield exp, OUT / exp / f"{e}-{seed}.parquet", PORTS
            for n in [500, 1000, 2000]:
                exp = f"{family}_n{n}"
                if family == "mlp":
                    folder = (
                        ROOT / "main"
                        if n == 1000
                        else (ROOT / f"n{n}" if seed == 11 else OUT / f"n{n}")
                    )
                elif family == "kronos" and n == 500:
                    folder = OUT / "kronos_h2"
                else:
                    folder = OUT / exp
                yield exp, folder / f"{e}-{seed}.parquet", PORTS
        for n in [500, 1000, 2000]:
            for e in ["fhs", "dcc"]:
                folder = (
                    ROOT / "main"
                    if n == 1000
                    else (
                        ROOT / f"n{n}" if seed == 11 and e == "fhs" else OUT / f"n{n}"
                    )
                )
                yield f"{e}_n{n}", folder / f"{e}-{seed}.parquet", PORTS
        folder = ROOT / "main" if seed == 11 else OUT / "h2_mlp"
        yield "mlp_full_h2", folder / f"g1-{seed}.parquet", PORTS
        for exp in ["hmm", "ff5", "mamba", "kronos_lora"]:
            engine = "kronos" if exp == "kronos_lora" else exp
            yield exp, OUT / exp / f"{engine}-{seed}.parquet", PORTS
        for e in ["kronos", "g1", "fhs"]:
            yield (
                "zero_shot_matched",
                ROOT / f"extended_kronos{seed}" / f"{e}-{seed}.parquet",
                PORTS,
            )
        for name in sorted(PORTS):
            for e in [
                "caviar",
                "lgbm",
                "rwc",
                "timeweight",
                "transformer",
                "gas",
                "g1control",
            ]:
                if e == "gas" and seed != 11:
                    continue
                yield (
                    "portfolio_comparators",
                    OUT / "comparators" / name / f"{e}-{seed}.parquet",
                    {name},
                )


def windows(f, exp):
    yield "all", f
    stress = f[f.event != "normal"]
    if len(stress):
        yield "stress", stress
    if exp.startswith("crypto"):
        for month, g in f.groupby(
            (f.date - pd.Timedelta(nanoseconds=1)).dt.strftime("%Y-%m")
        ):
            yield month, g


def metrics(f):
    g = f.groupby(["portfolio", "mode", "level"], sort=False)
    d = g.agg(
        observations=("date", "size"),
        hits=("hit", "sum"),
        breach=("hit", "mean"),
        fz0=("fz0", "mean"),
        fz0_valid=("fz0", "count"),
        pinball=("pinball", "mean"),
        tail_ratio=("tail_ratio", "mean"),
    ).reset_index()
    d["z2"] = (1 - d.pop("tail_ratio") / (1 - d.level)).where(
        d.fz0_valid == d.observations
    )
    return d


def h2(f, exp, e, seed):
    if "independent" not in set(f["mode"]):
        return []
    rows = []
    for (port, level), g in f[f["mode"].isin(["gate", "independent"])].groupby(
        ["portfolio", "level"]
    ):
        h = g.pivot(index="date", columns="mode", values="hit")
        a = h.gate.to_numpy()
        b = h.independent.to_numpy()
        # Paired circular blocks on dates, Bonferroni upper bounds over five portfolios.
        n = len(h)
        k = 10
        reps = 1999
        starts = np.random.default_rng(72391).integers(n, size=(reps, (n + k - 1) // k))

        def means(v):
            v = np.r_[v, v[:k]]
            cs = np.r_[0, np.cumsum(v)]
            block = (cs[starts + k] - cs[starts]).sum(1)
            extra = starts.shape[1] * k - n
            if extra:
                block -= cs[starts[:, -1] + k] - cs[starts[:, -1] + k - extra]
            return block / n

        alpha = 1 - level
        diff = abs(a.mean() - alpha) - abs(b.mean() - alpha)
        upper = np.quantile(abs(means(a) - alpha) - abs(means(b) - alpha), 0.99)
        rows.append(
            dict(
                experiment=exp,
                engine=e,
                seed=seed,
                portfolio=port,
                level=level,
                days=n,
                shared_hits=int(a.sum()),
                independent_hits=int(b.sum()),
                abs_breach_delta=diff,
                upper=upper,
                within_half_point=upper < 0.005,
            )
        )
    return rows


@lru_cache(maxsize=None)
def portfolio_losses(folder):
    # The base suite holds weights for derived experiments with the same asset universe.
    if not (folder / "portfolios.npz").exists():
        return portfolio_losses(ROOT / "main")
    cfg = json.loads((folder / "manifest.json").read_text())
    weights = np.load(folder / "portfolios.npz")
    if "unit" in cfg:
        dates = pd.date_range(cfg["start"], cfg["end"], freq=cfg["unit"])
    else:
        source = {
            "cross_dxy": "cross_market_dxy.csv",
            "cross_long": "cross_market.csv",
            "cross_wti": "cross_market_wti.csv",
        }.get(folder.name)
        path = (
            Path("data/completion") / source if source else Path("data/etf_prices.csv")
        )
        p = price_panel(path, cfg["assets"], skip_incomplete=folder.name == "cross_wti")
        dates = p.returns.loc[cfg["start"] : cfg["end"]].index
        np.testing.assert_allclose(
            p.returns.loc[dates], weights["returns"], atol=1e-14, rtol=0
        )
    values = -np.einsum("td,tdp->tp", weights["returns"], weights["weights"])
    return pd.DataFrame(values, index=dates, columns=weights["names"])


def collect(require=False):
    sums = []
    audit = []
    missing = []
    contrasts = []
    hrows = []
    diagnostics = []
    generation = []
    primary = {}
    for exp, path, ports in expected():
        if not path.exists():
            missing.append(dict(experiment=exp, source=str(path)))
            continue
        e, seed = path.stem.rsplit("-", 1)
        seed = int(seed)
        f = pd.read_parquet(path)
        m = json.loads((path.parent / "manifest.json").read_text())
        keys = ["portfolio", "mode", "level"]
        sizes = f.groupby(keys).size()
        if (
            f.duplicated(["date", *keys]).any()
            or set(f.portfolio) != ports
            or set(f.level) != LEVELS
            or not sizes.eq(m["test_days"]).all()
            or sizes.size != len(ports) * 3 * f["mode"].nunique()
        ):
            raise ValueError(str(path))
        if (
            not np.isfinite(f[["loss", "var", "es"]]).all().all()
            or (f.es < f["var"] - 1e-12).any()
        ):
            raise ValueError(str(path))
        dates = f.date.drop_duplicates().sort_values()
        if (
            len(dates) != m["test_days"]
            or dates.iloc[0] != pd.Timestamp(m["start"])
            or dates.iloc[-1] != pd.Timestamp(m["end"])
        ):
            raise ValueError(f"Invalid dates in {path}")
        if e in ("g1", "g1dit", "kronos", "ff5", "hmm", "mamba") and not GEN <= set(
            f["mode"]
        ):
            raise ValueError(f"Missing calibration modes in {path}")
        if exp in (
            "mlp_full_h2",
            "dit_n1000",
            "kronos_n500",
            "mlp_matched",
            "dit_matched",
        ) and "independent" not in set(f["mode"]):
            raise ValueError(f"Missing H2 in {path}")
        realized = f.pivot_table(
            index="date", columns="portfolio", values="loss", aggfunc="first"
        )
        expected_loss = portfolio_losses(path.parent).loc[
            realized.index, realized.columns
        ]
        np.testing.assert_allclose(realized, expected_loss, atol=1e-12, rtol=0)
        # Check every reported mode and confidence level against its realized loss.
        consistent = f.groupby(["date", "portfolio"]).loss.agg(["min", "max"])
        np.testing.assert_allclose(
            consistent["min"], consistent["max"], atol=1e-13, rtol=0
        )
        f = f.assign(**scores(f))
        if require:
            day_events = f[["date", "event"]].drop_duplicates().sort_values("date")
            for row in quality(
                path.parent, path.stem, dates, day_events.event.to_numpy()
            ):
                generation.append(dict(experiment=exp, engine=e, seed=seed, **row))
            if exp in ("etf24", "cross_long"):
                primary_group = primary.setdefault((exp, seed), {})
                for eng, mode in [("g1", "gate"), ("g1", "experts"), ("fhs", "pot")]:
                    if eng == e:
                        primary_group[f"{e}-{mode}"] = f.query(
                            "portfolio=='equal' and level==.975 and mode==@mode"
                        ).copy()
            for (portfolio, mode, level), g in f.groupby(keys, sort=False):
                d = summarize(g, level, contiguous=exp != "cross_wti")
                diagnostics.append(
                    dict(
                        experiment=exp,
                        engine=e,
                        seed=seed,
                        portfolio=portfolio,
                        mode=mode,
                        level=level,
                        **d,
                    )
                )
        for window, part in windows(f, exp):
            sums.append(
                metrics(part).assign(experiment=exp, engine=e, seed=seed, window=window)
            )
        audit.append(
            dict(
                experiment=exp,
                engine=e,
                seed=seed,
                source=str(path),
                start=dates.iloc[0],
                end=dates.iloc[-1],
                origins=len(dates),
                portfolios=len(ports),
                modes=f["mode"].nunique(),
                levels=3,
                rows=len(f),
            )
        )
        if "independent" in set(f["mode"]) and exp != "mlp_n1000":
            hrows += h2(f, exp, e, seed)
        if exp in (
            "ff5",
            "hmm",
            "mamba",
            "mlp_n1000",
            "kronos_lora",
            "dit_matched",
            "zero_shot_matched",
        ):
            contrasts.append(
                f.query("mode=='gate' and portfolio=='equal' and level==.975")[
                    ["date", "loss", "fz0"]
                ].assign(engine=e, seed=seed, experiment=exp)
            )
    out = OUT / "report"
    out.mkdir(exist_ok=True)
    pd.DataFrame(audit).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(missing, columns=["experiment", "source"]).to_csv(
        out / "missing.csv", index=False
    )
    pd.concat(sums, ignore_index=True).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(hrows).to_csv(out / "h2.csv", index=False)
    if require:
        pd.DataFrame(diagnostics).to_csv(out / "backtests.csv", index=False)
        pd.DataFrame(generation).to_csv(out / "quality.csv", index=False)
        h1 = []
        etests = []
        for (exp, seed), group in primary.items():
            checks, _, comparison = hypotheses(group, [])
            h1.extend(dict(experiment=exp, seed=seed, **v) for v in checks)
            etests.extend(dict(experiment=exp, seed=seed, **v) for v in comparison)
        pd.DataFrame(h1).to_csv(out / "h1.csv", index=False)
        pd.DataFrame(etests).to_csv(out / "comparative_e.csv", index=False)
    contrasts = pd.concat(contrasts)
    pairs = []
    for seed in SEEDS:
        by = {
            (k, e): g.set_index("date")
            for (k, e), g in contrasts[contrasts.seed == seed].groupby(
                ["experiment", "engine"]
            )
        }
        choices = [(k, k, "mlp_n1000", "g1") for k in ["ff5", "hmm", "mamba"]] + [
            (k, e, "zero_shot_matched", base)
            for k, e in [("kronos_lora", "kronos"), ("dit_matched", "g1dit")]
            for base in ["kronos", "g1", "fhs"]
        ]
        for k, e, k0, e0 in choices:
            if (k, e) not in by or (k0, e0) not in by:
                continue
            a = by[k, e]
            b = by[k0, e0].loc[a.index]
            np.testing.assert_allclose(a.loss, b.loss, atol=1e-12, rtol=0)
            x = (a.fz0 - b.fz0).to_numpy()
            idx = block_indices([np.arange(len(x))], repeats=1999)
            lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
            pairs.append(
                dict(
                    candidate=k,
                    engine=e,
                    control=k0,
                    control_engine=e0,
                    seed=seed,
                    days=len(x),
                    fz0_difference=x.mean(),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    print(len(audit), "verified matrix entries;", len(missing), "pending", flush=True)
    if require and missing:
        raise ValueError("Incomplete forecast matrix")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--require-complete", action="store_true")
    collect(p.parse_args().require_complete)
