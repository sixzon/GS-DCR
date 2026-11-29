"""Paired daily Kronos LoRA and path-budget experiments, with fresh independent marginals."""

import argparse
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .crypto import RELEASE, KronosMarginals, couple
from .data import ASSETS, price_panel
from .extension import DailyKronos, read_chart, sha
from .kronos_daily import sample_day
from .run import run

ROOT = Path("data/extension/etf")
MODEL = Path(os.environ.get("GSDCR_KRONOS_DIR", "/tmp/gsdcr-model"))


def frames():
    prices = pd.read_csv("data/etf_prices.csv", index_col=0, parse_dates=True)
    for symbol in ASSETS:
        f = read_chart(ROOT / f"{symbol}.json")
        f = f.loc[f.index.intersection(prices.index)].copy()
        ohlc = f[["open", "high", "low", "close"]].mul(
            prices.loc[f.index, symbol] / f.close, axis=0
        )
        f = ohlc.assign(volume=f.volume, amount=ohlc.mean(1) * f.volume)
        idx = f.index
        yield (
            idx,
            f.to_numpy("float32"),
            np.stack([idx.minute, idx.hour, idx.weekday, idx.day, idx.month], axis=1),
        )


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 4, bias=False)
        self.up = nn.Linear(4, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def adapt(predictor, seed, folder):
    net = predictor.model
    net.requires_grad_(False)
    for layer in net.transformer:
        for name in ["q_proj", "v_proj"]:
            setattr(layer.self_attn, name, Adapter(getattr(layer.self_attn, name)))
    trainable = {n: v for n, v in net.named_parameters() if v.requires_grad}
    checkpoint = folder / f"adapter-{seed}.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        with torch.no_grad():
            for n, v in trainable.items():
                v.copy_(state[n])
        return
    x = []
    stamps = []
    obs = []
    for idx, values, s in frames():
        for t in range(24, idx.searchsorted(RELEASE)):
            window = values[t - 24 : t + 1]
            norm = (window - window[:-1].mean(0)) / (window[:-1].std(0) + 1e-5)
            x.append(np.clip(norm, -5, 5))
            stamps.append(s[t - 24 : t])
            obs.append(idx[t])
    x = torch.tensor(np.stack(x))
    st = torch.tensor(np.stack(stamps), dtype=torch.float)
    with torch.no_grad():
        seq = [predictor.tokenizer.encode(b, half=True) for b in x.split(32)]
        ids = [torch.cat([a[k] for a in seq]) for k in [0, 1]]
    opt = torch.optim.AdamW(trainable.values(), lr=0.001)
    g = torch.Generator().manual_seed(seed)
    log = []
    for step in range(250):
        ix = torch.randint(len(x), (16,), generator=g)
        a, b = (z[ix] for z in ids)
        logits, ctx = net.decode_s1(a[:, :-1], b[:, :-1], st[ix])
        fine = net.decode_s2(ctx, a[:, -1:])[:, -1]
        objective = nn.functional.cross_entropy(
            logits[:, -1], a[:, -1]
        ) + nn.functional.cross_entropy(fine, b[:, -1])
        opt.zero_grad()
        objective.backward()
        opt.step()
        log.append(float(objective.detach()))
    torch.save({n: v.detach() for n, v in trainable.items()}, checkpoint)
    (folder / f"training-{seed}.json").write_text(
        json.dumps(
            dict(
                train_start=str(min(obs)),
                train_end=str(max(obs)),
                asset_windows=len(obs),
                trainable=sum(v.numel() for v in trainable.values()),
                rank=4,
                loss=log,
                steps=250,
            ),
            indent=2,
        )
    )


class IndependentKronos(DailyKronos):
    def __init__(self, main, extra, warm):
        super().__init__(main, warm)
        self.extra = extra

    def sample(self, n, features, rng):
        if n == 500:
            return super().sample(n, features, rng)
        if n != 2500:
            raise ValueError(n)
        return np.concatenate(
            [
                couple(v, self.pit[-252:], rng)
                for v in np.split(self.extra[self.index], 5)
            ]
        )


def experiment(kind, seed):
    p = price_panel(Path("data/etf_prices.csv"))
    dates = p.returns.index
    warm = dates.searchsorted(RELEASE)
    first = warm + 32
    origins = dates[warm:]
    base = Path(f"results/extended_kronos{seed}")
    folder = Path("results/completion") / (
        "kronos_lora" if kind == "lora" else "kronos_h2"
    )
    folder.mkdir(exist_ok=True)
    model = KronosMarginals(MODEL, seed).predictor
    torch.set_num_threads(1)
    if kind == "lora":
        adapt(model, seed, folder)
    paths = 500 if kind == "lora" else 2500
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    old = []
    extra = []
    for j, (idx, x, stamps) in enumerate(frames()):
        if kind != "lora":
            import hashlib

            symbol = ASSETS[j]
            key = hashlib.sha256(
                (
                    sha(ROOT / f"{symbol}.json")
                    + sha(Path("data/etf_prices.csv"))
                    + str((origins[0], origins[-1], seed, 500, 24, "v1"))
                ).encode()
            ).hexdigest()[:18]
            old.append(
                np.load(Path("data/extension/kronos_cache") / f"{symbol}_{key}.npy")
            )
        dest = cache / f"{ASSETS[j]}-{seed}.npy"
        if not dest.exists():
            arr = []
            for k, t in enumerate(idx.get_indexer(origins)):
                if t < 24:
                    raise ValueError("Invalid context")
                rng = torch.Generator().manual_seed(
                    seed * 100000003
                    + j * 100000
                    + k
                    + (90217013 if kind != "lora" else 0)
                )
                arr.append(
                    sample_day(
                        model,
                        x[t - 24 : t],
                        stamps[t - 24 : t],
                        paths,
                        rng,
                        verify=k == 0,
                    )
                )
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.save(out, arr)
            tmp.replace(dest)
        extra.append(np.load(dest))
        print(kind, seed, ASSETS[j], flush=True)
    draws = np.stack(extra, axis=2)
    warm_r = p.returns.iloc[warm:first].to_numpy()
    w = np.load(base / "portfolios.npz")
    meta = json.loads((base / "manifest.json").read_text())
    cases = (
        [(folder, 500, DailyKronos(draws, warm_r), False)]
        if kind == "lora"
        else [
            (folder, 500, IndependentKronos(np.stack(old, axis=2), draws, warm_r), True)
        ]
    )
    if kind != "lora":
        for n in [1000, 2000]:
            cases.append(
                (
                    Path(f"results/completion/kronos_n{n}"),
                    n,
                    DailyKronos(draws[:, :n], warm_r),
                    False,
                )
            )
    for out, n, engine, h2 in cases:
        out.mkdir(exist_ok=True)
        conf = {k: v for k, v in meta.items() if k != "seed"}
        conf.update(scenarios=n, experiment=kind, h2=h2)
        (out / "manifest.json").write_text(json.dumps(conf, indent=2))
        f, q = run(
            p,
            first,
            len(dates),
            "kronos",
            seed,
            n,
            252,
            h2,
            (w["names"], w["weights"]),
            model=engine,
        )
        f.to_parquet(out / f"kronos-{seed}.parquet", index=False)
        np.savez_compressed(out / f"kronos-{seed}-quality.npz", observations=q)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("kind", choices=["lora", "h2"])
    arg.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    a = arg.parse_args()
    with threadpool_limits(1):
        for s in a.seeds:
            experiment(a.kind, s)
