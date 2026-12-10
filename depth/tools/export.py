"""Export a trained ViT-Depth checkpoint for deployment: A1 merges the two HFDConv kernels of the DAM projections
fc2-fc4 into one 3x3 conv each (exact; fc1 is already the A2 low-rank conv). Writes OUT_DIR/vit_depth_a1.pth and
OUT_DIR/vit_depth_a1.py (use them together with test.py / demo.py) and checks that the outputs are unchanged.

    python depth/tools/export.py CONFIG CHECKPOINT OUT_DIR [--cpu]
"""
import argparse
import copy
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.engine import load_config, load_weights, save_checkpoint, use_cpu_deformable_attention  # noqa: E402


def merge_a1(model):
    dam = model.backbone.dam
    for name in ('fc2', 'fc3', 'fc4'):
        h = getattr(dam, name)
        if not hasattr(h, 'conv1_1'):
            continue
        w1, b1 = h.conv1_1.get_weight()
        c = nn.Conv2d(h.conv1_2.in_channels, h.conv1_2.out_channels, 3, padding=1, bias=True).to(w1.device)
        c.weight.data.copy_(w1 + h.conv1_2.weight)
        c.bias.data.copy_(b1 + h.conv1_2.bias)
        setattr(dam, name, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('checkpoint'); ap.add_argument('out_dir')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    cfg_p, ck_p, out = (os.path.abspath(p) for p in (a.config, a.checkpoint, a.out_dir))
    os.chdir(ROOT)
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cpu' if a.cpu else 'cuda')
    if a.cpu:
        use_cpu_deformable_attention()
    cfg = load_config(cfg_p)
    m = build_model(cfg.model, pretrained=False)
    load_weights(m, ck_p)
    m = m.to(dev).eval()
    n0 = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 3, *cfg.data['input_size'], device=dev)
    with torch.no_grad():
        y0 = m(x)
        merge_a1(m)
        y1 = m(x)
    ecfg = copy.deepcopy(cfg)
    ecfg.model.backbone.hfd_merged = True
    e = build_model(ecfg.model, pretrained=False)
    e.load_state_dict(m.state_dict(), strict=True)
    e = e.to(dev).eval()
    with torch.no_grad():
        y2 = e(x)
    d1 = float((y1 - y0).abs().max() / y0.abs().max())
    d2 = float((y2 - y0).abs().max() / y0.abs().max())
    n1 = sum(p.numel() for p in e.parameters())
    save_checkpoint(os.path.join(out, 'vit_depth_a1.pth'), e, source=ck_p)
    ecfg.dump(os.path.join(out, 'vit_depth_a1.py'))
    print(f'params {n0 / 1e6:.3f}M -> {n1 / 1e6:.3f}M; max relative output change: merge {d1:.2e}, reload {d2:.2e}')
    print('written', os.path.join(out, 'vit_depth_a1.pth'), os.path.join(out, 'vit_depth_a1.py'))


if __name__ == '__main__':
    main()
