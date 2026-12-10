"""CPU checks for ViT-Depth (no GPU needed; deformable attention runs through its PyTorch fallback).
  1. the ViT-Depth and same-head baseline configs build; SRA placement, A2 fc1 and parameter counts;
  2. the ImageNet DeiT-T weights load into the backbone;
  3. forward pass at 384 x 608 gives a positive depth map at the input resolution, and the loss backpropagates;
  4. optimiser groups: layer-wise decay on the backbone, x10 on the head, no weight decay on norms / biases;
  5. metrics: a perfect prediction scores 0 error / d1 = 1; a 2x prediction gives scale error log 2 and median-scaled
     error 0;
  6. the A1 export is exact and reloads strictly;
  7. if FLSea-VI is (partly) downloaded: a training and a test sample load with the expected shapes.
Usage: CUDA_VISIBLE_DEVICES= python depth/tests/check_depth.py
"""
import copy
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.engine import load_config, use_cpu_deformable_attention  # noqa: E402
from vitdepth.losses import DepthLoss  # noqa: E402
from vitdepth.metrics import DepthEvaluator  # noqa: E402
from vitdepth.optim import build_optimizer  # noqa: E402

ok = True


def chk(name, cond, msg=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, msg, flush=True)


def main():
    os.chdir(ROOT)
    use_cpu_deformable_attention()
    torch.manual_seed(0)
    cfg = load_config(os.path.join(ROOT, 'depth/configs/vit_depth_tiny_flsea.py'))
    m = build_model(cfg.model, pretrained=True).eval()
    bb = m.backbone
    sra = [i for i, b in enumerate(bb.blocks) if type(b.attn).__name__ == 'SRAttention']
    win = [i for i, b in enumerate(bb.blocks) if type(b.attn).__name__ == 'WindowedAttention']
    chk('SRA in blocks 2/5/8/11, global attention elsewhere', sra == [2, 5, 8, 11] and not win, f'SRA {sra}, windowed {win}')
    chk('A2 low-rank fc1', type(bb.dam.fc1).__name__ == 'LowRankConv')
    nb = sum(p.numel() for p in bb.parameters()) / 1e6
    nh = sum(p.numel() for p in m.head.parameters()) / 1e6
    chk('backbone = ViT-UAR-T (10.068M, as for SUIM)', abs(nb - 10.068) < 0.002, f'{nb:.3f}M')
    chk('head about 2.3M', 2.0 < nh < 2.6, f'{nh:.3f}M; total {nb + nh:.3f}M (UW-Depth: 15.6M)')
    base = load_config(os.path.join(ROOT, 'depth/configs/vit_uwa_tiny_depth_flsea.py'))
    mb = build_model(base.model, pretrained=False)
    nbb = sum(p.numel() for p in mb.backbone.parameters()) / 1e6
    chk('baseline = original ViT-UWA-T backbone (10.265M)', abs(nbb - 10.265) < 0.002 and not any(
        type(b.attn).__name__ == 'SRAttention' for b in mb.backbone.blocks), f'{nbb:.3f}M')

    # pretrained weights: patch embedding must differ from a random init
    r = build_model(cfg.model, pretrained=False)
    same = torch.allclose(r.backbone.patch_embed.proj.weight, bb.patch_embed.proj.weight)
    chk('DeiT-T ImageNet weights loaded', not same)

    x = torch.randn(2, 3, *cfg.data['input_size'])
    m.train()
    y = m(x)
    chk('forward: depth at input resolution, positive, within max_depth', y.shape == (2, 1, 384, 608) and
        float(y.min()) > 0 and float(y.max()) <= cfg.model.head['max_depth'], f'{tuple(y.shape)}, {float(y.min()):.2f}-{float(y.max()):.2f} m')
    chk('initial prediction near init_depth (3 m)', abs(float(y.median()) - 3.0) < 1.5, f'median {float(y.median()):.2f} m')
    gt = torch.rand(2, 1, 384, 608) * 8 + 0.5
    gt[:, :, :50] = 0  # holes
    crit = DepthLoss(**cfg.loss)
    losses = crit(y, gt, gt > 1e-3)
    losses['loss'].backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    chk('loss backpropagates, finite gradients', torch.isfinite(losses['loss']) and len(g) > 0 and all(torch.isfinite(t).all() for t in g),
        f"silog {float(losses['silog']):.3f}, {len(g)} tensors with gradients")
    crit2 = DepthLoss(silog=dict(alpha=10.0, lam=0.85), grad_weight=0.5)
    l2 = crit2(y.detach(), gt, gt > 1e-3)
    chk('optional gradient loss runs', torch.isfinite(l2['grad']), f"grad {float(l2['grad']):.3f}")

    opt, groups = build_optimizer(m, cfg.optimizer)
    scales = sorted({round(gr['lr_scale'], 4) for gr in groups})
    head = [gr for gr in groups if all(n.startswith('head.') for n in gr['names'])]
    params = dict(m.named_parameters())
    nd = [n for gr in groups if gr['weight_decay'] == 0 for n in gr['names']]
    wd = [n for gr in groups if gr['weight_decay'] > 0 for n in gr['names']]
    chk('optimizer: head x10, embeddings 0.9^13, adapter x1',
        max(scales) == 10.0 and abs(min(scales) - 0.9 ** 13) < 1e-4 and 1.0 in scales and len(head) >= 1, f'lr scales {scales[:3]}..{scales[-2:]}')
    chk('no weight decay exactly on 1-D params and position / level embeddings',
        all(params[n].ndim == 1 or 'pos_embed' in n or 'level_embed' in n for n in nd)
        and all(params[n].ndim > 1 and 'pos_embed' not in n and 'level_embed' not in n for n in wd)
        and any('pos_embed' in n for n in nd), f'{len(nd)} without, {len(wd)} with weight decay')

    ev = DepthEvaluator()
    g0 = gt[0, 0].clone()
    ev.update(g0.clone(), g0, 'canyons/u_canyon/x')
    r0 = ev.result()
    chk('perfect prediction: zero error, d1 = 1', r0['full']['abs_rel'] < 1e-9 and r0['full']['rmse'] < 1e-6 and r0['full']['d1'] == 1.0
        and 'u_canyon' in r0['sites'] and len(r0['bins']) > 0)
    ev = DepthEvaluator()
    ev.update(2 * g0, g0)
    r1 = ev.result()['full']
    chk('2x prediction: scale error log 2, median-scaled error 0', abs(r1['scale_err'] - math.log(2)) < 1e-6 and r1['abs_rel_ms'] < 1e-6
        and abs(r1['abs_rel'] - 1.0) < 1e-6)
    step = torch.ones(100, 100) * 2.0
    step[:, 50:] = 4.0
    ev = DepthEvaluator()
    ev.update(step.clone(), step)
    chk('boundary metric finds the depth step', 'edge_abs_rel' in ev.result()['full'])

    from export import merge_a1
    m.eval()
    xe = torch.randn(1, 3, 384, 608)
    with torch.no_grad():
        y0 = m(xe)
        merge_a1(m)
        y1 = m(xe)
    ecfg = copy.deepcopy(cfg)
    ecfg.model.backbone.hfd_merged = True
    e = build_model(ecfg.model, pretrained=False).eval()
    e.load_state_dict(m.state_dict(), strict=True)
    with torch.no_grad():
        y2 = e(xe)
    d = float(max((y1 - y0).abs().max(), (y2 - y0).abs().max()) / y0.abs().max())
    ne = sum(p.numel() for p in e.parameters()) / 1e6
    chk('A1 export exact and reloads strictly', d < 1e-5, f'max rel diff {d:.1e}; params after export {ne:.3f}M')

    root = os.path.join(ROOT, cfg.data['root'])
    if os.path.exists(os.path.join(root, 'splits', 'train.txt')):
        from vitdepth.data import FLSeaDepth
        for split, train in (('train', True), ('test', False)):
            ds = FLSeaDepth(root, split, input_size=cfg.data['input_size'], train=train)
            idx = next((i for i, rel in enumerate(ds.items) if all(os.path.exists(p) for p in ds.paths(rel))), None)
            if idx is None:
                print(f'SKIP {split} sample: not downloaded yet')
                continue
            s = ds[idx]
            exp = (1, 384, 608) if train else (1, 608, 968)
            v = s['depth'][s['depth'] > 0]
            chk(f'{split} sample loads', s['img'].shape == (3, 384, 608) and tuple(s['depth'].shape) == exp,
                f"{s['name']}: valid {v.numel() / s['depth'].numel():.0%}, depth {float(v.min()):.2f}-{float(v.max()):.2f} m")
    else:
        print('SKIP dataset checks: FLSea-VI not prepared')
    print('ALL PASS' if ok else 'SOME FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
