"""Small CPU conditional velocity diffusion with a joint residual MLP and DDIM sampling."""

import numpy as np
import torch
from torch import nn
from scipy.special import expit
from scipy.signal import lfilter


class AssetDiT(nn.Module):
    """One adaptive LayerNorm attention block over per-asset innovation tokens."""

    def __init__(self, assets, feature_count, width=24):
        super().__init__()
        self.assets = assets
        self.asset_id = nn.Parameter(torch.randn(1, assets, width) * 0.02)
        self.embed = nn.Linear(2, width)
        self.condition = nn.Sequential(
            nn.Linear(feature_count - assets + 2, width),
            nn.SiLU(),
            nn.Linear(width, 4 * width),
        )
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(width, 3, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        d = self.assets
        h = self.embed(torch.stack((x[:, :d], x[:, d : 2 * d]), dim=-1)) + self.asset_id
        s1, b1, s2, b2 = self.condition(x[:, 2 * d :]).unsqueeze(1).chunk(4, dim=-1)
        z = self.norm1(h) * (1 + s1) + b1
        h = h + self.attention(z, z, z, need_weights=False)[0]
        return self.out(h + self.ff(self.norm2(h) * (1 + s2) + b2)).squeeze(-1)


class SelectiveSSM(nn.Module):
    """Small Mamba-style input-dependent diagonal state space scan over asset tokens."""

    def __init__(self, assets, features, width=8, states=2):
        super().__init__()
        self.assets = assets
        self.embedding = nn.Linear(2, width)
        self.position = nn.Parameter(torch.randn(assets, width) * 0.02)
        self.condition = nn.Linear(features - assets + 2, width)
        self.gate = nn.Linear(width, width)
        self.conv = nn.Conv1d(width, width, 3, padding=2, groups=width)
        self.select = nn.Linear(width, width + 2 * states)
        self.log_a = nn.Parameter(
            torch.arange(1, states + 1).float().log().repeat(width, 1)
        )
        self.skip = nn.Parameter(torch.ones(width))
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        d = self.assets
        u = self.embedding(torch.stack((x[:, :d], x[:, d : 2 * d]), -1))
        u = u + self.position + self.condition(x[:, 2 * d :])[:, None]
        gate = nn.functional.silu(self.gate(u))
        h = nn.functional.silu(self.conv(u.transpose(1, 2))[:, :, :d].transpose(1, 2))
        width, states = self.log_a.shape
        delta, b, c = self.select(h).split((width, states, states), -1)
        delta = nn.functional.softplus(delta).clamp(max=2)
        decay = (-delta[..., None] * self.log_a.exp().clamp(max=2)).exp()
        hidden = (delta * h)[..., None] * b[:, :, None, :]
        # Associative composition of consecutive affine transitions. This avoids
        # dividing by tiny decay products during forward and backward propagation.
        stride = 1
        while stride < d:
            hidden = torch.cat(
                (
                    hidden[:, :stride],
                    hidden[:, stride:] + decay[:, stride:] * hidden[:, :-stride],
                ),
                dim=1,
            )
            decay = torch.cat(
                (decay[:, :stride], decay[:, stride:] * decay[:, :-stride]), dim=1
            )
            stride *= 2
        y = (hidden * c[:, :, None, :]).sum(-1) + self.skip * h
        return self.out(u + gate * y).squeeze(-1)


class Diffusion:
    def __init__(self, seed, backbone="mlp"):
        self.backbone = backbone
        torch.set_num_threads(1)
        self.torch_rng = torch.Generator().manual_seed(seed)
        self.seed = seed
        self.net = None
        self.finetune_steps = 130

    def fit(self, history, features):
        d = history.shape[1]
        init = history[:30].var(axis=0).clip(1e-10)
        # Discard initialization period before constructing training examples.
        filtered = lfilter(
            [0.06], [1, -0.94], history**2, axis=0, zi=(0.94 * init)[None]
        )[0]
        h = np.vstack((init, filtered))
        self.h = h[-1].copy()
        logvol = np.log(np.sqrt(h[30:-1]))
        cond = np.column_stack((logvol, features[30:]))
        self.mu, self.sd = cond.mean(0), np.maximum(cond.std(0), 0.05)
        c = torch.tensor((cond - self.mu) / self.sd, dtype=torch.float32)
        z = history[30:] / np.sqrt(h[30:-1])
        self.center = z.mean(0)
        self.chol = np.linalg.cholesky(np.cov(z.T) + np.eye(d) * 1e-5)
        clean = torch.tensor(
            np.linalg.solve(self.chol, (z - self.center).T).T, dtype=torch.float32
        )
        tail = torch.tensor(
            (z.mean(1) < np.quantile(z.mean(1), 0.1)), dtype=torch.float32
        )
        if self.net is None:
            with torch.random.fork_rng():
                torch.manual_seed(self.seed)
                self.net = nn.Sequential(
                    nn.Linear(d + c.shape[1] + 2, 48),
                    nn.SiLU(),
                    nn.Linear(48, 48),
                    nn.SiLU(),
                    nn.Linear(48, d),
                )
                if self.backbone == "dit":
                    self.net = AssetDiT(d, c.shape[1])
                elif self.backbone == "mamba":
                    self.net = SelectiveSSM(d, c.shape[1])
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=0.002)
            steps = 420
        else:
            steps = self.finetune_steps
            self.finetune_steps = 130
        for _ in range(steps):
            idx = torch.randint(len(z), (128,), generator=self.torch_rng)
            phi = torch.rand((128, 1), generator=self.torch_rng) * np.pi / 2
            a, b = phi.cos(), phi.sin()
            eps = torch.randn((128, d), generator=self.torch_rng)
            noisy = a * clean[idx] + b * eps
            target = a * eps - b * clean[idx]
            pred = self.net(torch.cat((noisy, c[idx], a, b), dim=1))
            loss = ((pred - target).square().mean(1) * (1 + 0.5 * tail[idx])).mean()
            self.opt.zero_grad()
            loss.backward()
            if self.backbone == "mamba":
                nn.utils.clip_grad_norm_(
                    self.net.parameters(), max_norm=1.0, error_if_nonfinite=True
                )
            self.opt.step()
        if self.backbone != "mlp":
            return
        self.layers = [
            (layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
            for layer in self.net
            if isinstance(layer, nn.Linear)
        ]

    def sample(self, n, features, rng):
        c = (np.r_[np.log(np.sqrt(self.h)), features] - self.mu) / self.sd
        z = rng.standard_normal((n, len(self.h)), dtype=np.float32)
        angles = np.linspace(np.pi / 2, 0, 7)
        if self.backbone != "mlp":
            with torch.inference_mode():
                noisy = torch.from_numpy(z)
                for phi, end in zip(angles, angles[1:]):
                    cond = torch.tensor(
                        np.r_[c, np.cos(phi), np.sin(phi)], dtype=torch.float32
                    )
                    velocity = self.net(torch.cat((noisy, cond.expand(n, -1)), dim=1))
                    noisy = (
                        float(np.cos(end - phi)) * noisy
                        + float(np.sin(end - phi)) * velocity
                    )
                return (noisy.numpy() @ self.chol.T + self.center) * np.sqrt(self.h)
        w, b = self.layers[0]
        d = z.shape[1]
        for phi, end in zip(angles, angles[1:]):
            emb = np.r_[c, np.cos(phi), np.sin(phi)].astype("f")
            x = z @ w[:d] + (emb @ w[d:] + b)
            x *= expit(x)
            w2, b2 = self.layers[1]
            x = x @ w2 + b2
            x *= expit(x)
            w3, b3 = self.layers[2]
            velocity = x @ w3 + b3
            delta = np.float32(end - phi)
            z = np.cos(delta) * z + np.sin(delta) * velocity
        return (z @ self.chol.T + self.center) * np.sqrt(self.h)

    def observe(self, returns):
        self.h = 0.94 * self.h + 0.06 * returns**2
