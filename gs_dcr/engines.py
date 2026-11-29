"""Each sample call produces N joint one-day simple returns."""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


class HS:
    def fit(self, history, features):
        self.history = history[-1000:].copy()

    def sample(self, n, features, rng):
        return self.history[rng.integers(len(self.history), size=n)]

    def observe(self, returns):
        self.history = np.vstack((self.history[-999:], returns))


def variance_path(squares, unconditional, a, b):
    """Output h[t] before r[t], followed by the variance for tomorrow."""
    omega = (1 - a - b) * unconditional
    following = lfilter([1], [1, -b], omega + a * squares, zi=[b * unconditional])[0]
    return np.r_[unconditional, following]


class FHS:
    def fit(self, history, features):
        # Keep variance reductions independent of the incoming DataFrame memory layout.
        history = np.asfortranarray(history)
        var = np.maximum(history.var(axis=0), 1e-12)
        params, paths = [], []
        for series, v in zip(history.T, var):
            sq = series**2

            def objective(p):
                a, b = p
                if a + b >= 0.999:
                    return 1e6 + 1e4 * (a + b)
                h = variance_path(sq, v, a, b)[:-1]
                return np.mean(np.log(h) + sq / h)

            opt = minimize(
                objective,
                [0.06, 0.90],
                bounds=[(0.001, 0.3), (0.15, 0.997)],
                method="SLSQP",
                constraints=[{"type": "ineq", "fun": lambda p: 0.998 - p.sum()}],
            )
            if not opt.success:
                raise RuntimeError(f"GARCH fitting failed: {opt.message}")
            a, b = opt.x
            paths.append(variance_path(sq, v, a, b))
            params.append((a, b))
        self.a, self.b = np.array(params).T
        self.omega = var * (1 - self.a - self.b)
        h = np.array(paths).T
        self.residuals = (history / np.sqrt(h[:-1]))[-1000:]
        self.h = h[-1]

    def pool(self):
        return self.residuals * np.sqrt(self.h)

    def sample(self, n, features, rng):
        return self.residuals[rng.integers(len(self.residuals), size=n)] * np.sqrt(
            self.h
        )

    def observe(self, returns):
        z = returns / np.sqrt(self.h)
        self.residuals = np.vstack((self.residuals[-999:], z))
        self.h = self.omega + self.a * returns**2 + self.b * self.h


class DCC(FHS):
    """DCC recursion with prespecified dynamics and standardized multivariate t(6)."""

    def fit(self, history, features):
        super().fit(history, features)
        self.target = np.cov(self.residuals.T) + np.eye(history.shape[1]) * 1e-8
        self.q = self.target.copy()
        for z in self.residuals:
            self.update_q(z)

    def update_q(self, z):
        self.q = 0.02 * self.target + 0.035 * np.outer(z, z) + 0.945 * self.q

    def sample(self, n, features, rng):
        sd = np.sqrt(np.diag(self.q))
        chol = np.linalg.cholesky(self.q / np.outer(sd, sd))
        z = rng.normal(size=(n, len(sd))) @ chol.T
        return z * np.sqrt(4 / rng.chisquare(6, size=(n, 1))) * np.sqrt(self.h)

    def observe(self, returns):
        self.update_q(returns / np.sqrt(self.h))
        super().observe(returns)


def pot(losses, levels):
    """90% POT splice, GPD moments estimator with finite-ES regularization."""
    u = np.quantile(losses, 0.9, axis=0)
    exc = np.maximum(losses - u, 0)
    count = (losses > u).sum(axis=0)
    mean = exc.sum(axis=0) / count
    variance = (exc**2).sum(axis=0) / count - mean**2
    xi = np.clip(0.5 * (1 - mean**2 / np.maximum(variance, 1e-18)), -0.4, 0.45)
    beta = np.maximum(mean * (1 - xi), 1e-12)
    log_ratio = np.log((count / len(losses))[:, None] / (1 - levels))
    growth = np.expm1(xi[:, None] * log_ratio) / np.where(
        abs(xi[:, None]) > 1e-7, xi[:, None], 1
    )
    growth = np.where(abs(xi[:, None]) > 1e-7, growth, log_ratio)
    var = u[:, None] + beta[:, None] * growth
    es = var + (beta[:, None] + xi[:, None] * (var - u[:, None])) / (1 - xi[:, None])
    return var, es
