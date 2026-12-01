"""GAConv-v2-corrected: per-sample kernels and explicit latent protocol.

This is an independent implementation.  It does not modify the submitted
``model.GAconv_full`` module and therefore cannot silently change v1 runs.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


METHOD_VERSION = "GAConv-v2-corrected"


def autopad(k, p=None, d=1):
    effective = d * (k - 1) + 1 if d > 1 else k
    return effective // 2 if p is None else p


class DGPLCorrected(nn.Module):
    """DGPL with stochastic training and explicit deterministic evaluation."""

    def __init__(self, in_channels: int, latent_dim: int = 32, eval_latent: str = "mean"):
        super().__init__()
        if eval_latent not in {"mean", "sample"}:
            raise ValueError("eval_latent must be 'mean' or 'sample'")
        self.eval_latent = eval_latent
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_mu = nn.Sequential(
            nn.Conv2d(in_channels, latent_dim, 1), nn.SiLU(),
            nn.Conv2d(latent_dim, latent_dim, 1))
        self.fc_logvar = nn.Sequential(
            nn.Conv2d(in_channels, latent_dim, 1), nn.SiLU(),
            nn.Conv2d(latent_dim, latent_dim, 1))
        self.fc_alpha = nn.Sequential(
            nn.Conv2d(latent_dim * 2, latent_dim, 1), nn.SiLU(),
            nn.Conv2d(latent_dim, 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor):
        batch = x.shape[0]
        feat = self.gap(x)
        mu = self.fc_mu(feat).view(batch, -1)
        logvar = self.fc_logvar(feat).view(batch, -1).clamp(-10.0, 10.0)
        if self.training or self.eval_latent == "sample":
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        alpha = self.fc_alpha(torch.cat((mu, z), dim=1).view(batch, -1, 1, 1))
        return alpha, mu, logvar


class GAConvCorrected(nn.Module):
    """Per-sample Gaussian-modulated convolution with connected KL state."""

    default_act = nn.SiLU()

    def __init__(self, c1: int, c2: int, k=3, s: int = 1, p=None, g: int = 1,
                 d: int = 1, act=True, use_dgpl: bool = True,
                 latent_dim: int = 32, reduction: int = 16, L: int = 32,
                 eval_latent: str = "mean"):
        super().__init__()
        kernels = [k] if isinstance(k, int) else list(k)
        self.c1, self.c2 = c1, c2
        self.num_kernels = len(kernels)
        self.stride, self.groups, self.dilation = s, g, d
        self.use_dgpl = use_dgpl
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        for index, kernel_size in enumerate(kernels):
            conv = nn.Conv2d(c1, c2, kernel_size, s, autopad(kernel_size, p, d),
                             groups=g, dilation=d, bias=False)
            self.convs.append(conv)
            self.bns.append(nn.BatchNorm2d(c2))
            self.register_buffer(f"base_weights_{index}", self._gaussian(kernel_size))
        self.dgpl = DGPLCorrected(c1, latent_dim, eval_latent) if use_dgpl else None
        d_se = max(c2 // reduction, L)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c2, d_se, 1), self.default_act)
        self.fcs = nn.ModuleList(nn.Conv2d(d_se, c2, 1) for _ in kernels)
        self.softmax = nn.Softmax(dim=1)
        self.last_kl: Optional[torch.Tensor] = None
        self.last_alpha: Optional[torch.Tensor] = None
        self.last_weighted_kernels: list[torch.Tensor] = []

    @staticmethod
    def _gaussian(k: int) -> torch.Tensor:
        center, sigma = k // 2, k / 2.0
        yy, xx = np.mgrid[:k, :k]
        weights = np.exp(-((yy - center) ** 2 + (xx - center) ** 2) / (2 * sigma ** 2))
        weights = (weights / weights.max()).astype(np.float32)
        return torch.from_numpy(weights).view(1, 1, k, k)

    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar = logvar.clamp(-10.0, 10.0)
        return -0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp(), dim=1)

    def _per_sample_conv(self, x: torch.Tensor, conv: nn.Conv2d,
                         position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = x.shape
        # [B,Cout,Cin/groups,K,K], one independently modulated kernel per sample.
        weighted = conv.weight.unsqueeze(0) * position
        grouped_x = x.reshape(1, batch * channels, height, width)
        grouped_w = weighted.reshape(batch * self.c2, channels // self.groups,
                                     *conv.kernel_size)
        out = F.conv2d(grouped_x, grouped_w, None, self.stride, conv.padding,
                       self.dilation, batch * self.groups)
        return out.view(batch, self.c2, out.shape[-2], out.shape[-1]), weighted

    def forward(self, x: torch.Tensor, return_kl: bool = False,
                kl_reduction: str = "mean"):
        batch = x.shape[0]
        if self.dgpl is not None:
            alpha, mu, logvar = self.dgpl(x)
            per_sample = self.kl_divergence(mu, logvar)
            if kl_reduction == "mean":
                kl = per_sample.mean()
            elif kl_reduction == "sum":
                kl = per_sample.sum()
            elif kl_reduction == "none":
                kl = per_sample
            else:
                raise ValueError("kl_reduction must be mean, sum, or none")
        else:
            alpha = x.new_full((batch, 1, 1, 1), 0.5)
            kl = x.new_zeros(())
        self.last_alpha = alpha
        self.last_kl = kl  # intentionally connected to autograd in training
        feats, kernels = [], []
        for index, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            base = getattr(self, f"base_weights_{index}")
            alpha5 = alpha.unsqueeze(1)
            position = alpha5 + (1.0 - alpha5) * base.unsqueeze(0)
            out, weighted = self._per_sample_conv(x, conv, position)
            feats.append(self.act(bn(out)))
            kernels.append(weighted)
        self.last_weighted_kernels = kernels
        merged = sum(feats)
        latent = self.fc(self.gap(merged))
        attention = self.softmax(torch.stack([fc(latent) for fc in self.fcs], dim=1))
        output = (torch.stack(feats, dim=1) * attention).sum(dim=1)
        return (output, kl) if return_kl else output

    def set_eval_latent(self, mode: str) -> None:
        if mode not in {"mean", "sample"}:
            raise ValueError("mode must be 'mean' or 'sample'")
        if self.dgpl is not None:
            self.dgpl.eval_latent = mode


# Stable public alias used by the isolated v2 model factory.
GAConv = GAConvCorrected
