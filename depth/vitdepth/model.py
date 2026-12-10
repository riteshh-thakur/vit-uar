"""ViT-Depth model: ViT-UAR backbone + light DPT-style fusion decoder + metric depth output.

Backbone (unchanged ViT-UAR, dense-prediction layout as for SUIM): HFCP + patch embedding, 12 ViT blocks with global
attention, SRA 2x2 in blocks 2/5/8/11, DAM (A2 rank-32 fc1) and VDCF interactions. It returns F1-F4 at strides
4/8/16/32 with C channels each (C = 192 for T).

Head (DPT fusion decoder; the 'reassemble' stage of DPT is not needed because F1-F4 are already spatial maps):
    P_i      = Conv1x1(C -> D)(F_i)                                   i = 1..4
    R_4      = Up(RCU(P_4))                     -> size of P_3, then Conv1x1(D -> D)
    R_i      = Up(RCU(R_{i+1} + RCU(P_i)))      -> size of P_{i-1} (x2 for i = 1), then Conv1x1(D -> D)
    depth    = max_depth * sigmoid(Conv1x1(ReLU(Conv3x3(Up2(Conv3x3(R_1))))))     at the input resolution
RCU(x) = x + Conv3x3(ReLU(Conv3x3(ReLU(x)))). With D = 128 the head has about 2.3M parameters.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ROOT


class ResidualConvUnit(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class FusionBlock(nn.Module):
    def __init__(self, ch, with_skip):
        super().__init__()
        self.skip_rcu = ResidualConvUnit(ch) if with_skip else None
        self.rcu = ResidualConvUnit(ch)
        self.out_conv = nn.Conv2d(ch, ch, 1)

    def forward(self, x, skip=None, size=None):
        if skip is not None:
            x = x + self.skip_rcu(skip)
        x = self.rcu(x)
        if size is None:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        else:
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=True)
        return self.out_conv(x)


class DPTDepthHead(nn.Module):
    def __init__(self, in_channels=192, channels=128, max_depth=20.0, min_depth=1e-3, init_depth=3.0):
        super().__init__()
        self.max_depth, self.min_depth = max_depth, min_depth
        self.proj = nn.ModuleList([nn.Conv2d(in_channels, channels, 1, bias=False) for _ in range(4)])
        self.fuse = nn.ModuleList([FusionBlock(channels, with_skip=(i < 3)) for i in range(4)])  # fuse[3] = deepest
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(channels // 2, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1))
        # start near a typical scene depth instead of max_depth / 2
        p = min(max(init_depth / max_depth, 1e-3), 1 - 1e-3)
        nn.init.constant_(self.out[-1].bias, math.log(p / (1 - p)))

    def forward(self, feats):
        p = [proj(f) for proj, f in zip(self.proj, feats)]
        x = self.fuse[3](p[3], size=p[2].shape[-2:])
        x = self.fuse[2](x, p[2], size=p[1].shape[-2:])
        x = self.fuse[1](x, p[1], size=p[0].shape[-2:])
        x = self.fuse[0](x, p[0])  # stride 2
        d = torch.sigmoid(self.out(x).float()) * self.max_depth
        return d.clamp(min=self.min_depth)


class ViTDepth(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, img):
        depth = self.head(self.backbone(img))
        if depth.shape[-2:] != img.shape[-2:]:
            depth = F.interpolate(depth, size=img.shape[-2:], mode='bilinear', align_corners=True)
        return depth


def build_backbone(cfg):
    """ViT-UAR backbone (vituar/det/backbone.py: fp32-safe attention, padding mask). With sra_blocks=[] and fc1_rank=0
    it is the original ViT-UWA backbone (used for the same-head baseline)."""
    import mmdet_custom  # noqa: F401  (registers the ViT-UWA modules)
    from vituar.det.backbone import ViTUAR
    cfg = dict(cfg)
    pre = cfg.get('pretrained')
    if pre and not os.path.isabs(pre):
        cfg['pretrained'] = os.path.join(ROOT, pre)
    if pre and not os.path.exists(cfg['pretrained']):
        raise FileNotFoundError(f"ImageNet weights not found: {cfg['pretrained']} (see depth/README.md)")
    cfg.pop('type', None)
    return ViTUAR(**cfg)


def build_model(model_cfg, pretrained=True):
    bcfg = dict(model_cfg['backbone'])
    if not pretrained:
        bcfg['pretrained'] = None
    backbone = build_backbone(bcfg)
    hcfg = dict(model_cfg['head'])
    hcfg.setdefault('in_channels', bcfg['embed_dim'])
    return ViTDepth(backbone, DPTDepthHead(**hcfg))
