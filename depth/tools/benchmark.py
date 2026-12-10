"""Cost of ViT-Depth: parameters (as trained and after the A1 export), GMACs at the input resolution, and FPS.

GMACs = mmcv's per-module counter (convolutions, linear layers, norms) plus the terms it cannot see, added
analytically: attention matrix products (global 2*N*N*C; SRA 2*N*N'*C with N' = N/4), SRA's functional q / kv
projections, and the functional conv of the authors' HFDConv. The bilinear sampling inside deformable attention is
not counted (small). mmcv reports MACs, often written as FLOPs in papers (1 MAC = 1 FLOP convention).
FPS and peak GPU memory: batch 1, CUDA, after warm-up, fp32 and fp16.

    python depth/tools/benchmark.py CONFIG [--cpu]   (--cpu: parameters and GMACs only)
"""
import argparse
import copy
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.engine import load_config, use_cpu_deformable_attention  # noqa: E402


def analytic_extra(model, H, W):
    bb = model.backbone
    C = bb.embed_dim
    N = (H // 16) * (W // 16)
    ex = dict(attn_matmul=0.0, sra_proj=0.0, hfd_conv=0.0)
    for blk in bb.blocks:
        name = type(blk.attn).__name__
        if name == 'SRAttention':
            n2 = math.ceil(H / 16 / blk.attn.r) * math.ceil(W / 16 / blk.attn.r)
            ex['attn_matmul'] += 2 * N * n2 * C
            ex['sra_proj'] += N * C * C + n2 * 2 * C * C
        elif name == 'WindowedAttention':
            ex['attn_matmul'] += 2 * N * 14 * 14 * C
        else:
            ex['attn_matmul'] += 2 * N * N * C
    for i, s in zip((1, 2, 3, 4), (4, 8, 16, 32)):
        f = getattr(bb.dam, f'fc{i}')
        if hasattr(f, 'conv1_2'):
            ex['hfd_conv'] += f.conv1_2.in_channels * C * 9 * (H // s) * (W // s)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--runs', type=int, default=100)
    a = ap.parse_args()
    cfg_p = os.path.abspath(a.config)
    os.chdir(ROOT)
    if a.cpu:
        use_cpu_deformable_attention()
    cfg = load_config(cfg_p)
    H, W = cfg.data['input_size']
    dev = torch.device('cpu' if a.cpu else 'cuda')
    m = build_model(cfg.model, pretrained=False).eval()
    nb = sum(p.numel() for p in m.backbone.parameters()) / 1e6
    nh = sum(p.numel() for p in m.head.parameters()) / 1e6
    ecfg = copy.deepcopy(cfg)
    ecfg.model.backbone.hfd_merged = True
    ne = sum(p.numel() for p in build_model(ecfg.model, pretrained=False).parameters()) / 1e6
    print(f'params: backbone {nb:.3f}M + head {nh:.3f}M = {nb + nh:.3f}M as trained; {ne:.3f}M after A1 export')

    from mmcv.cnn import get_model_complexity_info
    m = m.to(dev)
    macs, _ = get_model_complexity_info(m, (3, H, W), as_strings=False, print_per_layer_stat=False)
    ex = analytic_extra(m, H, W)
    tot = macs + sum(ex.values())
    print(f'GMACs at {H}x{W}: counted {macs / 1e9:.1f} + attention/functional {sum(ex.values()) / 1e9:.1f} '
          f"({', '.join(f'{k} {v / 1e9:.1f}' for k, v in ex.items())}) = {tot / 1e9:.1f}")
    if a.cpu:
        return
    x = torch.randn(1, 3, H, W, device=dev)
    for amp in (False, True):
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=amp):
            for _ in range(20):
                m(x)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(a.runs):
                m(x)
            torch.cuda.synchronize()
        dt = (time.time() - t) / a.runs
        mem = torch.cuda.max_memory_allocated() / 2 ** 20
        print(f'{"fp16" if amp else "fp32"}: {dt * 1000:.1f} ms/image, {1 / dt:.1f} FPS, peak memory {mem:.0f} MB '
              f'on {torch.cuda.get_device_name(0)}')


if __name__ == '__main__':
    main()
