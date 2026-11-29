"""Optional AVX-512 FP32 implementation of the fixed 12-asset AssetDiT DDIM sampler."""

import ctypes
import numpy as np
import torch


class NativeDiT:
    def __init__(self, model, library):
        from .diffusion import AssetDiT

        self.model = model
        net = model.net
        if (
            not isinstance(net, AssetDiT)
            or net.asset_id.shape != (1, 12, 24)
            or net.attention.num_heads != 3
        ):
            raise ValueError(
                "Native sampler requires the original 12-asset, 24-wide DiT"
            )
        self.ddim = ctypes.CDLL(str(library)).ddim
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.ddim.argtypes = [ctypes.c_int] + [array] * 13 + [ctypes.c_float] * 3
        self.ddim.restype = None
        linear = [
            net.attention.in_proj_weight,
            net.attention.in_proj_bias,
            net.attention.out_proj.weight,
            net.attention.out_proj.bias,
            net.ff[0].weight,
            net.ff[0].bias,
            net.ff[2].weight,
            net.ff[2].bias,
            net.out.weight,
        ]
        self.weights = [np.ascontiguousarray(v.detach().numpy()) for v in linear]
        self.head_bias = net.out.bias.item()
        embed = net.embed.weight.detach().numpy()
        self.noise_weight = np.ascontiguousarray(embed[:, 0])
        self.vol_weight = embed[:, 1]
        self.intercept = (net.asset_id[0] + net.embed.bias).detach().numpy()
        angles = np.linspace(np.pi / 2, 0, 7)
        self.time = np.stack((np.cos(angles[:-1]), np.sin(angles[:-1])), axis=1)
        self.alpha, self.beta = (
            np.cos(angles[1] - angles[0]),
            np.sin(angles[1] - angles[0]),
        )

    @torch.inference_mode()
    def sample(self, n, features, rng):
        m = self.model
        context = (np.r_[np.log(np.sqrt(m.h)), features] - m.mu) / m.sd
        condition = np.column_stack(
            (np.broadcast_to(context[12:], (6, len(context) - 12)), self.time)
        )
        modulation = (
            m.net.condition(torch.tensor(condition, dtype=torch.float32))
            .contiguous()
            .numpy()
        )
        initial = np.ascontiguousarray(
            self.intercept + context[:12, None] * self.vol_weight, dtype=np.float32
        )
        z = rng.standard_normal((n, 12), dtype=np.float32)
        self.ddim(
            n,
            z,
            initial,
            self.noise_weight,
            modulation,
            *self.weights,
            self.head_bias,
            self.alpha,
            self.beta,
        )
        return (z @ m.chol.T + m.center) * np.sqrt(m.h)
