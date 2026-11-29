"""Score a completed experiment directory and preserve per-window comparisons."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2, norm


def scores(df):
    q, e, y = (df[col].to_numpy() for col in ("var", "es", "loss"))
    p = 1 - df.level.to_numpy()
    hit = (y > q).astype(float)
    excess = np.maximum(y - q, 0)
    positive_es = np.where(e > 0, e, np.nan)
    e_stat = np.divide(excess, p * (e - q), out=np.full(len(q), np.nan), where=e > q)
    return dict(
        hit=hit,
        pinball=excess - (y - q) * p,
        fz0=excess / (p * positive_es) + q / positive_es + np.log(positive_es) - 1,
        tail_ratio=hit * y / positive_es,
        log_step=np.log1p(0.05 * (e_stat - 1)),
    )


def loglik(k, n, p):
    return xlogy(k, p) + xlogy(n - k, 1 - p)


def coverage(hit, p, contiguous=True):
    n, k = len(hit), hit.sum()
    uc = max(0, 2 * (loglik(k, n, k / n) - loglik(k, n, p)))
    ind, cc, dq = np.nan, np.nan, np.nan
    if contiguous and n > 6:
        prev, next_ = hit[:-1], hit[1:]
        trans = np.bincount((prev * 2 + next_).astype(int), minlength=4).reshape(2, 2)
        if (trans.sum(1) > 0).all() and 0 < next_.sum() < n - 1:
            likelihood = sum(
                loglik(row[1], row.sum(), row[1] / row.sum()) for row in trans
            )
            lr = max(0, 2 * (likelihood - loglik(next_.sum(), n - 1, next_.mean())))
            ind, cc = chi2.sf(lr, 1), chi2.sf(lr + uc, 2)
        X = np.column_stack(
            [np.ones(n - 4)] + [hit[4 - i : n - i] - p for i in range(1, 5)]
        )
        residual = hit[4:] - p
        if np.linalg.matrix_rank(X) == 5:
            fitted = X @ np.linalg.lstsq(X, residual, rcond=None)[0]
            dq = chi2.sf(fitted @ fitted / (p * (1 - p)), 5)
    return dict(uc_p=chi2.sf(uc, 1), ind_p=ind, cc_p=cc, dq_p=dq)


def summarize(g, level, contiguous):
    hit, p = g.hit.to_numpy(), 1 - level
    count = hit.sum()
    valid = g.log_step.notna().all()
    positive_es = np.isfinite(g.tail_ratio).all()
    roll = (
        pd.Series(hit).rolling(250).mean().dropna()
        if contiguous
        else pd.Series(dtype=float)
    )
    out = dict(
        days=len(g),
        hits=int(count),
        breach=hit.mean(),
        pinball=g.pinball.mean(),
        fz0=g.fz0.mean(),
        fz0_valid_days=g.fz0.notna().sum(),
        z1=1 - g.tail_ratio.sum() / count if count and positive_es else np.nan,
        z2=1 - g.tail_ratio.mean() / p if positive_es else np.nan,
        peak_log_e=max(0, g.log_step.cumsum().max())
        if contiguous and valid
        else np.nan,
        es_e_valid_days=g.log_step.notna().sum(),
        roll250_mae=(roll - p).abs().mean(),
        gate_fast=(g.gamma > 0.08).mean(),
    )
    if level == 0.99 and len(roll):
        exceptions = np.rint(roll * 250)
        out.update(
            green=(exceptions <= 4).mean(),
            yellow=((exceptions >= 5) & (exceptions <= 9)).mean(),
            red=(exceptions >= 10).mean(),
        )
    return out | coverage(hit, p, contiguous)


def signature_mean(path, mask, length=5):
    """Mean degree-1 and degree-2 signature of contiguous five-step paths."""
    increments = np.column_stack((np.full(len(path), 1 / length), 100 * path))
    windows = np.lib.stride_tricks.sliding_window_view(
        increments, length, axis=0
    ).transpose(0, 2, 1)
    keep = np.convolve(mask.astype(int), np.ones(length, int), "valid") == length
    blocks = windows[keep]
    if not len(blocks):
        return np.array([np.nan])
    previous = blocks.cumsum(1) - 0.5 * blocks
    second = np.einsum("nki,nkj->ij", previous, blocks) / len(blocks)
    return np.r_[blocks.sum(1).mean(0), second.ravel()]


def quality(folder, key, dates, events):
    path = folder / f"{key}-quality.npz"
    if not path.exists():
        return []
    gen, real, _, _ = np.hsplit(np.load(path)["observations"], 4)
    rows = []
    for window, mask in [
        ("all", np.ones(len(real), bool)),
        ("stress", events != "normal"),
        ("normal", events == "normal"),
    ]:
        if mask.sum() < 20:
            continue
        mats = [np.corrcoef(z[mask].T) for z in (gen, real)]
        eq = [z.mean(1) for z in (gen, real)]

        def features(s):
            loss = -s[mask]
            tail = np.sort(loss)[-max(5, int(0.05 * len(loss))) :]
            hill = 1 / np.log(tail / tail[0]).mean() if tail[0] > 0 else np.nan
            keep = mask[1:] & mask[:-1]
            ac = np.corrcoef(s[1:][keep] ** 2, s[:-1][keep] ** 2)[0, 1]
            lev = np.corrcoef(s[:-1][keep], s[1:][keep] ** 2)[0, 1]
            return [hill, ac, lev, *np.quantile(loss, [0.95, 0.975, 0.99])]

        a, b = map(features, eq)
        row = dict(
            run=key,
            window=window,
            days=int(mask.sum()),
            corr_rmse=np.mean((mats[0] - mats[1]) ** 2) ** 0.5,
            signature_mmd2=np.sum(
                (signature_mean(gen, mask) - signature_mean(real, mask)) ** 2
            ),
        )
        for j, col in enumerate(["hill", "sq_ac1", "leverage", "q95", "q975", "q99"]):
            row[col + "_generated"], row[col + "_real"] = a[j], b[j]
        rows.append(row)
    return rows


def economics(g, weights, returns):
    exposure = np.minimum(1, 0.015 / np.maximum(g.es.to_numpy(), 1e-10))
    w = weights * exposure[:, None]
    gross = np.sum(w * returns, axis=1)
    post = w * (1 + returns) / (1 + gross[:, None])
    turnover = abs(w - np.vstack((np.zeros(w.shape[1]), post[:-1]))).sum(1)
    rows = []
    for bps in (0, 5, 10):
        nav = np.r_[1, np.cumprod(1 + gross - bps * 0.0001 * turnover)]
        rows.append(
            dict(
                cost_bps=bps,
                max_drawdown=(1 - nav / np.maximum.accumulate(nav)).max(),
                mean_daily_traded=turnover.mean(),
                ending_nav=nav[-1],
                mean_risky_weight=exposure.mean(),
            )
        )
    return rows


def block_indices(groups, repeats=1999, length=10):
    rng = np.random.default_rng(487)
    arrays = []
    for idx in groups:
        n = len(idx)
        starts = rng.integers(n, size=(repeats, (n + length - 1) // length, 1))
        offsets = (starts + np.arange(length)) % n
        arrays.append(idx[offsets.reshape(repeats, -1)[:, :n]])
    return np.concatenate(arrays, axis=1)


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    return adjusted


def comparative_e(candidate, benchmark, p=0.025):
    """Positive joint score improvement bets, for unlevered long-only simple losses <= 1."""
    y = candidate.loss.to_numpy()
    usable = (candidate.es.to_numpy() > 0) & (benchmark.es.to_numpy() > 0)
    if not usable.all():
        # A forecast-only abstention has unit wealth and preserves calendar order.
        pos, neg = np.zeros(len(y)), np.zeros(len(y))
        pos[usable], neg[usable] = comparative_e(
            candidate.iloc[usable], benchmark.iloc[usable], p
        )
        return pos, neg
    if (y > 1).any():
        raise ValueError(
            "loss exceeds the ex-ante upper bound for the equal-weight long book"
        )

    def loss_score(df, x):
        q, e = df["var"].to_numpy(), df.es.to_numpy()
        return (np.maximum(x - q, 0) + p * (e + q)) / (2 * np.sqrt(e))

    def advantage(x):
        return loss_score(benchmark, x) - loss_score(candidate, x)

    # Piecewise linear between the two forecasts; flat to the left of both VaRs.
    knots = [
        np.minimum(candidate["var"], benchmark["var"].to_numpy()).to_numpy(),
        candidate["var"].to_numpy(),
        benchmark["var"].to_numpy(),
        np.ones(len(y)),
    ]
    bound = np.max(np.abs(np.stack([advantage(k) for k in knots])), axis=0)
    gain = np.divide(advantage(y), bound, out=np.zeros(len(y)), where=bound > 0)
    if (abs(gain) > 1 + 1e-8).any():
        raise ValueError("predictable score bound violated")
    return np.log1p(0.5 * gain), np.log1p(-0.5 * gain)


def hypotheses(primary, independent):
    h1, h2, comparison = [], [], []
    if {"g1-gate", "fhs-pot", "g1-experts"} <= primary.keys():
        main = primary["g1-gate"].query("event != 'normal'").reset_index(drop=True)
        if len(main):
            groups = [
                group.index.to_numpy() for _, group in main.groupby("event", sort=False)
            ]
            idx = block_indices(groups)
            a = main.tail_ratio.to_numpy() / 0.025
            for base in ["fhs-pot", "g1-experts"]:
                other = primary[base].set_index("date").loc[main.date]
                usable = (main.es.to_numpy() > 0) & (other.es.to_numpy() > 0)
                pos, neg = comparative_e(main, other)
                for event, g in main.groupby("event", sort=False):
                    ix = g.index.to_numpy()
                    comparison.append(
                        dict(
                            baseline=base,
                            event=event,
                            days=len(ix),
                            scored_days=int(usable[ix].sum()),
                            candidate_log_e_end=pos[ix].sum(),
                            candidate_log_e_peak=max(0, pos[ix].cumsum().max()),
                            baseline_log_e_end=neg[ix].sum(),
                            baseline_log_e_peak=max(0, neg[ix].cumsum().max()),
                        )
                    )
                days = dict(
                    baseline=base, days=len(main), scored_days=int(usable.sum())
                )
                if not usable.all():
                    h1.append(
                        dict(
                            **days,
                            abs_z2_delta=np.nan,
                            ci_low=np.nan,
                            ci_high=np.nan,
                            p_one_sided=np.nan,
                            mean_fz0_delta=np.nan,
                            dm_hac_p=np.nan,
                        )
                    )
                    continue
                b = other.tail_ratio.to_numpy() / 0.025
                delta = abs(1 - a.mean()) - abs(1 - b.mean())
                boot = np.abs(1 - a[idx].mean(1)) - np.abs(1 - b[idx].mean(1))
                p = (1 + np.sum(boot - delta <= delta)) / (len(boot) + 1)
                diff = main.fz0.to_numpy() - other.fz0.to_numpy()
                # HAC covariance sums only within each contiguous stress episode.
                centered = diff - diff.mean()
                longvar = centered @ centered
                for k in range(1, 11):
                    cov = sum(
                        centered[g[k:]] @ centered[g[:-k]] for g in groups if len(g) > k
                    )
                    longvar += 2 * (1 - k / 11) * cov
                se = np.sqrt(max(0, longvar)) / len(diff)
                h1.append(
                    dict(
                        **days,
                        abs_z2_delta=delta,
                        ci_low=np.quantile(boot, 0.025),
                        ci_high=np.quantile(boot, 0.975),
                        p_one_sided=p,
                        mean_fz0_delta=diff.mean(),
                        dm_hac_p=2 * norm.sf(abs(diff.mean() / se)) if se else np.nan,
                    )
                )
            # Keep the prespecified comparison count when a test is unavailable.
            p_values = [
                r["p_one_sided"] if np.isfinite(r["p_one_sided"]) else 1 for r in h1
            ]
            for row, adj in zip(h1, holm(p_values)):
                row["p_holm"] = adj if np.isfinite(row["p_one_sided"]) else np.nan
    if independent is not None and len(independent):
        pairs = list(independent.groupby("portfolio"))
        for name, g in pairs:
            h = g.pivot(index="date", columns="mode", values="hit")
            a, b = h["gate"].to_numpy(), h["independent"].to_numpy()
            idx = block_indices([np.arange(len(h))])
            delta = abs(a.mean() - 0.025) - abs(b.mean() - 0.025)
            boot = np.abs(a[idx].mean(1) - 0.025) - np.abs(b[idx].mean(1) - 0.025)
            upper = np.quantile(boot, 1 - 0.05 / len(pairs))
            h2.append(
                dict(
                    portfolio=name,
                    days=len(h),
                    abs_breach_delta=delta,
                    simultaneous_upper=upper,
                    margin=0.005,
                    within_margin=upper < 0.005,
                )
            )
    return h1, h2, comparison


def evaluate(folder):
    summary, quality_rows, econ, recovery = [], [], [], []
    primary, independent = {}, None
    intraday = "unit" in json.loads((folder / "manifest.json").read_text())
    pos = np.load(folder / "portfolios.npz")
    for file in sorted(folder.glob("*.parquet")):
        engine, seed = file.stem.split("-")
        df = pd.read_parquet(file)
        df = df.assign(**scores(df))
        days = df[["date", "event"]].drop_duplicates()
        quality_rows += quality(folder, file.stem, days.date, days.event.to_numpy())
        for (mode, portfolio, level), g in df.groupby(
            ["mode", "portfolio", "level"], sort=False
        ):
            ident = dict(
                engine=engine,
                seed=int(seed),
                mode=mode,
                portfolio=portfolio,
                level=level,
            )
            samples = [("all", g, True), ("stress", g[g.event != "normal"], False)]
            samples.extend(
                (ev, sub, True) for ev, sub in g[g.event != "normal"].groupby("event")
            )
            for window, sub, contiguous in samples:
                if len(sub):
                    summary.append(
                        ident | dict(window=window) | summarize(sub, level, contiguous)
                    )
            if portfolio == "equal" and level == 0.975:
                if int(seed) == 11:
                    primary[f"{engine}-{mode}"] = g
                if intraday:
                    continue
                w = pos["weights"][:, :, list(pos["names"]).index("equal")]
                econ.extend(ident | row for row in economics(g, w, pos["returns"]))
                # First post-event date inside +/- 1 percentage point for 5 consecutive days.
                rates = pd.Series(g.hit.to_numpy()).rolling(250).mean().to_numpy()
                for event in set(g.event) - {"normal"}:
                    end = np.flatnonzero(g.event.to_numpy() == event)[-1]
                    after = rates[end + 1 :]
                    inside = abs(after - (1 - level)) <= 0.01000001
                    streak = (
                        np.convolve(inside.astype(int), np.ones(5, int), "valid")
                        if len(after) >= 5
                        else []
                    )
                    hits = np.flatnonzero(np.array(streak) == 5)
                    recovery.append(
                        ident
                        | dict(
                            event=event,
                            days_after_end=int(hits[0] + 5) if len(hits) else None,
                            followup_days=len(after),
                        )
                    )
        if engine == "g1" and int(seed) == 11 and "independent" in set(df["mode"]):
            independent = df.query("mode in ['gate','independent'] and level==0.975")
    h1, h2, comparison = hypotheses(
        primary, independent if independent is not None else []
    )
    for name, rows in [
        ("summary", summary),
        ("quality", quality_rows),
        ("economic", econ),
        ("recovery", recovery),
        ("h1", h1),
        ("h2", h2),
        ("comparative_e", comparison),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    print(folder, len(summary), "evaluation rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        evaluate(folder)
