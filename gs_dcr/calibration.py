import numpy as np

GRID = np.array([0.95, 0.975, 0.98, 0.985, 0.99, 0.995, 0.999])
MAIN = [0, 1, 4]


def quantiles(sorted_losses, probs):
    """Linear sample quantiles, with separate probabilities per portfolio."""
    position = np.clip(probs, 0, 1) * (len(sorted_losses) - 1)
    lo = position.astype(int)
    col = np.arange(sorted_losses.shape[1])[:, None]
    return sorted_losses[lo, col] * (1 - (position - lo)) + sorted_losses[
        np.minimum(lo + 1, len(sorted_losses) - 1), col
    ] * (position - lo)


def integrate(q, end):
    points = np.column_stack((q, np.maximum(end, q[:, -1])))
    bins = 0.5 * (points[:, 1:] + points[:, :-1]) * np.diff(np.r_[GRID, 1.0])
    return np.cumsum(bins[:, ::-1], axis=1)[:, ::-1] / (1 - GRID)


class Tracker:
    def __init__(self, p, mode):
        self.mode = mode
        self.buffer = np.zeros((p, len(GRID)))
        self.log_gate = np.zeros_like(self.buffer)
        self.rate = np.full_like(self.buffer, 0.08)
        self.rates = np.array([0.001, 0.01, 0.05])[:, None, None]
        self.alpha = np.broadcast_to(1 - GRID, (3, p, len(GRID))).copy()
        self.weights = np.full_like(self.alpha, 1 / 3)

    def forecast(self, raw, sorted_losses):
        if self.mode == "experts":
            prob = 1 - (self.alpha * self.weights).sum(0)
            q = quantiles(sorted_losses, prob)
        else:
            q = raw + self.buffer
        return np.maximum.accumulate(q, axis=1)

    def update(self, actual, q, scale, sorted_losses):
        hit = (actual[:, None] > q).astype(float)
        if self.mode == "experts":
            beta = (sorted_losses > actual).mean(0)[None, :, None]
            loss = np.maximum(
                (1 - GRID) * (beta - self.alpha), GRID * (self.alpha - beta)
            )
            w = self.weights * np.exp(-8 * loss)
            self.weights = 0.99 * w / w.sum(0) + 0.01 / len(w)
            self.alpha = np.clip(
                self.alpha + self.rates * ((1 - GRID) - (self.alpha > beta)), 0, 1
            )
        else:
            self.buffer += self.rate * scale[:, None] * (hit - (1 - GRID))
            if self.mode == "gate":
                # One-sided Bernoulli LR, restarted at the running minimum (CUSUM).
                p = 1 - GRID
                self.log_gate = np.maximum(
                    0,
                    self.log_gate
                    + hit * np.log(2)
                    + (1 - hit) * np.log((1 - 2 * p) / (1 - p)),
                )
                self.rate = np.where(self.log_gate >= np.log(4), 0.32, 0.08)
