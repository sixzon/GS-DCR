"""Optional FP32 sampling for the same fitted selective SSM, checked at each refit."""

import ctypes
import numpy as np
import torch
from .diffusion import Diffusion


class NativeSSM(Diffusion):
    def __init__(self, seed, library):
        super().__init__(seed, "mamba")
        self.ddim = ctypes.CDLL(str(library)).ssm_ddim
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.ddim.argtypes = [ctypes.c_int] + [array] * 12 + [ctypes.c_float] * 3
        self.ddim.restype = None
        angles = np.linspace(np.pi / 2, 0, 7)
        self.time = np.stack((np.cos(angles[:-1]), np.sin(angles[:-1])), axis=1)
        self.alpha, self.beta = (
            np.cos(angles[1] - angles[0]),
            np.sin(angles[1] - angles[0]),
        )
        self.errors = []

    def fit(self, history, features):
        super().fit(history, features)
        net = self.net
        if net.position.shape != (12, 8) or net.log_a.shape != (8, 2):
            raise ValueError(
                "Native SSM requires 12 asset tokens, width 8, and two states"
            )

        def array(v):
            return np.ascontiguousarray(v.detach().numpy())

        embed = array(net.embedding.weight)
        self.noise_weight = np.ascontiguousarray(embed[:, 0])
        self.vol_weight = embed[:, 1]
        self.intercept = array(net.position + net.embedding.bias)
        self.weights = [
            array(v)
            for v in [
                net.gate.weight,
                net.gate.bias,
                net.conv.weight[:, 0],
                net.conv.bias,
                net.select.weight,
                net.select.bias,
                net.log_a.exp().clamp(max=2),
                net.skip,
                net.out.weight,
            ]
        ]
        self.bias = net.out.bias.item()
        reference = super().sample(101, features[-1], np.random.default_rng(85))
        check = self.sample(101, features[-1], np.random.default_rng(85))
        np.testing.assert_allclose(check, reference, atol=3e-7, rtol=2e-5)
        self.errors.append(float(np.max(abs(reference - check))))

    @torch.inference_mode()
    def sample(self, n, features, rng):
        context = (np.r_[np.log(np.sqrt(self.h)), features] - self.mu) / self.sd
        cond = np.column_stack(
            (np.broadcast_to(context[12:], (6, len(context) - 12)), self.time)
        )
        modulation = self.net.condition(torch.tensor(cond, dtype=torch.float32)).numpy()
        initial = np.ascontiguousarray(
            (self.intercept + context[:12, None] * self.vol_weight)[None]
            + modulation[:, None],
            dtype=np.float32,
        )
        z = rng.standard_normal((n, 12), dtype=np.float32)
        self.ddim(
            n,
            z,
            initial,
            self.noise_weight,
            *self.weights,
            self.bias,
            self.alpha,
            self.beta,
        )
        return (z @ self.chol.T + self.center) * np.sqrt(self.h)
