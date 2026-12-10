"""Losses for metric depth on valid pixels only (FLSea ground truth has holes where photogrammetry failed).

SILog (Eigen et al. 2014, in the form used by BTS / AdaBins / UW-Depth):
    g = log(pred) - log(gt) over valid pixels,  L = alpha * sqrt( mean(g^2) - lambda * mean(g)^2 ),  alpha 10, lambda 0.85
Gradient matching (optional, MiDaS-style, applied to the log-depth error so it suits metric depth): the mean absolute
x / y gradient of g over pixel pairs where both pixels are valid, at `scales` resolutions (factor 2 each).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SILogLoss(nn.Module):
    def __init__(self, alpha=10.0, lam=0.85, eps=1e-6):
        super().__init__()
        self.alpha, self.lam, self.eps = alpha, lam, eps

    def forward(self, pred, gt, mask):
        g = torch.log(pred[mask].clamp(min=self.eps)) - torch.log(gt[mask].clamp(min=self.eps))
        if g.numel() == 0:
            return pred.sum() * 0
        var = (g ** 2).mean() - self.lam * g.mean() ** 2
        return self.alpha * torch.sqrt(var.clamp(min=1e-8))


class LogGradientLoss(nn.Module):
    def __init__(self, scales=4, eps=1e-6):
        super().__init__()
        self.scales, self.eps = scales, eps

    def forward(self, pred, gt, mask):
        g = torch.log(pred.clamp(min=self.eps)) - torch.log(gt.clamp(min=self.eps))
        g = g * mask
        m = mask.float()
        total = pred.sum() * 0
        for s in range(self.scales):
            if s:
                g = F.avg_pool2d(g, 2) * 4  # sum-pool the masked error ...
                m = F.avg_pool2d(m, 2) * 4
                g = torch.where(m > 0, g / m.clamp(min=1), torch.zeros_like(g))  # ... and average over valid pixels
                m = (m > 0).float()
            mx = m[..., :, 1:] * m[..., :, :-1]
            my = m[..., 1:, :] * m[..., :-1, :]
            gx = (g[..., :, 1:] - g[..., :, :-1]).abs() * mx
            gy = (g[..., 1:, :] - g[..., :-1, :]).abs() * my
            n = mx.sum() + my.sum()
            if n > 0:
                total = total + (gx.sum() + gy.sum()) / n
        return total / self.scales


class DepthLoss(nn.Module):
    def __init__(self, silog=dict(alpha=10.0, lam=0.85), grad_weight=0.0, grad_scales=4):
        super().__init__()
        self.silog = SILogLoss(**silog)
        self.grad_weight = grad_weight
        self.grad = LogGradientLoss(grad_scales) if grad_weight > 0 else None

    def forward(self, pred, gt, mask):
        pred = pred.float()
        losses = {'silog': self.silog(pred, gt, mask)}
        if self.grad is not None:
            losses['grad'] = self.grad_weight * self.grad(pred, gt, mask)
        losses['loss'] = sum(losses.values())
        return losses
