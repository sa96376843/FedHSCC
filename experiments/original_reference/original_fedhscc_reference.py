"""Equation reference for ORIGINAL FedHSCC; no extra division by two.

Written for manuscript checks from the saved original formula and the author's
2026-09-09 clarification. This is not recovered historical training code and
does not establish which implementation produced any archived result.
"""
import torch


def original_fedhscc_loss(x, beta=5.0, gamma=10.0, p=0.75, eps=1e-8):
    batch, features = x.shape
    if batch <= 1 or features <= 1:
        return x.sum() * 0.0
    z = x - x.mean(dim=0, keepdim=True)
    z = z / torch.sqrt(x.var(dim=0, correction=1, keepdim=True) + eps)
    a = z.T @ z / (batch - 1)
    off = a[~torch.eye(features, dtype=torch.bool, device=x.device)]
    magnitudes = off.detach().abs()
    upper = magnitudes > torch.quantile(magnitudes, p)
    penalty = torch.where(upper, gamma * off.square(), beta * off.abs())
    return penalty.sum() / (features * (features - 1))
