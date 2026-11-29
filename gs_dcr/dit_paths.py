"""Fit each full-sample DiT once and replay nested path budgets and independent draws."""

import json
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .data import price_panel
from .diffusion import Diffusion
from .run import run


class Replay:
    def __init__(self, common, independent):
        self.common = common
        self.independent = independent
        self.i = 0

    def fit(self, r, features):
        pass

    def sample(self, n, features, rng):
        if n == 5000:
            return self.independent[self.i]
        return self.common[self.i, :n]

    def observe(self, r):
        self.i += 1


def experiment(seed, stop=None):
    panel = price_panel(Path("data/etf_prices.csv"))
    first = panel.returns.index.searchsorted("2015")
    r = panel.returns.to_numpy()
    days = len(r) - first
    library = os.environ.get("GSDCR_DIT_LIBRARY")
    backend = "avx512" if library else "torch"
    root = Path("data/completion") / (
        f"dit_avx512_{seed}" if library else f"dit_draws_{seed}"
    )
    root.mkdir(exist_ok=True)
    meta = json.loads(Path("results/main/manifest.json").read_text())
    arrays = []
    for tag, n in [("common", 2000), ("independent", 5000)]:
        path = root / f"{tag}.npy"
        arrays.append(
            np.lib.format.open_memmap(
                path,
                mode="r+" if path.exists() else "w+",
                dtype="float32",
                shape=(days, n, r.shape[1]),
            )
        )
    done = root / "progress"
    saved = int(done.read_text()) if done.exists() else 0
    if stop is not None and stop % 32:
        raise ValueError("Stop at a durable checkpoint")
    model = Diffusion(seed, "dit")
    verified = []
    sample = model.sample
    for i, t in enumerate(range(first, len(r))):
        if stop is not None and i == stop:
            return
        if i % 252 == 0:
            model.fit(r[:t], panel.features[:t])
            if library:
                from .native_dit import NativeDiT

                native = NativeDiT(model, library)
                sample = native.sample
                reference = model.sample(
                    101, panel.features[t], np.random.default_rng(85)
                )
                check = sample(101, panel.features[t], np.random.default_rng(85))
                np.testing.assert_allclose(check, reference, rtol=2e-5, atol=3e-7)
                verified.append(
                    dict(
                        date=str(panel.returns.index[t].date()),
                        max_abs_error=float(abs(check - reference).max()),
                    )
                )
                (root / "verification.json").write_text(json.dumps(verified, indent=2))
        if i >= saved:
            for stream, arr in enumerate(arrays):
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, t, stream, 926])
                )
                # Fixed sub-batches bound peak attention memory on a CPU host.
                chunk = arr.shape[1] if library else 500
                for j in range(0, arr.shape[1], chunk):
                    arr[i, j : j + chunk] = sample(chunk, panel.features[t], rng)
            if (i + 1) % 32 == 0 or i + 1 == days:
                for arr in arrays:
                    arr.flush()
                tmp = done.with_suffix(".tmp")
                tmp.write_text(str(i + 1))
                tmp.replace(done)
                if (i + 1) % 128 == 0:
                    print(seed, i + 1, "/", days, flush=True)
        model.observe(r[t])
    base = np.load("results/main/portfolios.npz")
    for n in [500, 1000, 2000]:
        out = Path(f"results/completion/dit_n{n}")
        out.mkdir(exist_ok=True)
        conf = meta | dict(
            scenarios=n,
            independent=n == 1000,
            backend=backend,
            common_rng="per origin nested budgets",
        )
        (out / "manifest.json").write_text(json.dumps(conf, indent=2))
        df, q = run(
            panel,
            first,
            len(r),
            "g1dit",
            seed,
            n,
            252,
            n == 1000,
            (base["names"], base["weights"]),
            model=Replay(*arrays),
        )
        df.to_parquet(out / f"g1dit-{seed}.parquet", index=False)
        np.savez_compressed(out / f"g1dit-{seed}-quality.npz", observations=q)


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        for s in map(int, sys.argv[1:]) if sys.argv[1:] else [11, 29, 47]:
            experiment(s)
