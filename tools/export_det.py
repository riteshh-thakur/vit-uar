"""ViT-UAR export (detection models): trained checkpoint -> deployable checkpoint + config, then evaluation of the RELOADED model.
Steps (no retraining):
  A1 (always): merge the two HFDConv kernels of fc2-fc4 into one stored 3x3 conv (exact);
  MLP pruning (optional, --prune r): remove a fraction r of every MLP's hidden neurons, ranked by Taylor importance,
  and refit fc2 (+bias) in closed form (ridge; lambda chosen on held-out calibration images) to reproduce the original
  MLP output. Calibration uses training images with the training pipeline and the detection loss.
Usage: python tools/export_det.py CONFIG CKPT OUT_DIR [--prune 0.30] [--ncal 128] [--no-eval]"""
import argparse, copy, json, os, sys, time
import torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DET = os.path.join(ROOT, 'detection')
sys.path[:0] = [DET, ROOT]
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, load_state_dict, wrap_fp16_model
from mmdet.apis import single_gpu_test
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector
import mmdet_custom, vituar.det  # noqa

LAMS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def merge_a1(m):
    for name in ('fc2', 'fc3', 'fc4'):
        h = getattr(m.backbone.dam, name)
        w1, b1 = h.conv1_1.get_weight()
        c = nn.Conv2d(h.conv1_2.in_channels, h.conv1_2.out_channels, 3, padding=1, bias=True).to(w1.device)
        c.weight.data.copy_(w1 + h.conv1_2.weight); c.bias.data.copy_(b1 + h.conv1_2.bias)
        setattr(m.backbone.dam, name, c)


def calibrate(m, ds_tr, ncal, nheld, dev):
    """Gram matrices of each block's MLP hidden activations (fit / held-out) and Taylor importance (mean over images
    of (sum_tokens a * dL/da)^2), from the detection loss on training images."""
    for mod in m.modules():
        if hasattr(mod, 'fp16_enabled'): mod.fp16_enabled = True
    blocks = m.backbone.blocks; NB = len(blocks)
    hid = [b.mlp.fc1.out_features for b in blocks]
    for p in m.parameters(): p.requires_grad_(False)
    for b in blocks: b.mlp.fc1.weight.requires_grad_(True)
    G = [[torch.zeros(h + 1, h + 1, dtype=torch.float64, device=dev) for _ in range(2)] for h in hid]
    T = [torch.zeros(h, dtype=torch.float64, device=dev) for h in hid]
    cur = [None] * NB
    def mk(j):
        def pre(mod, inp):
            h = inp[0]
            if h.requires_grad: h.retain_grad()
            cur[j] = h
        return pre
    hooks = [b.mlp.fc2.register_forward_pre_hook(mk(j)) for j, b in enumerate(blocks)]
    dl = build_dataloader(ds_tr, samples_per_gpu=1, workers_per_gpu=2, num_gpus=1, dist=False, shuffle=True, seed=0)
    mp = MMDataParallel(m, device_ids=[0]); SC = 256.0; used = 0
    for data in dl:
        if used >= ncal: break
        held = used >= ncal - nheld
        with torch.cuda.amp.autocast(): loss = mp.train_step(data, None)['loss']
        if not torch.isfinite(loss): continue
        (loss * SC).backward()
        if all(c is not None and c.grad is not None and torch.isfinite(c.grad).all() for c in cur):
            for j in range(NB):
                h = cur[j]; g = h.grad.float() / SC; hf = h.detach().float().reshape(-1, hid[j])
                ha = torch.cat([hf, hf.new_ones(hf.shape[0], 1)], 1)
                G[j][int(held)] += (ha.t() @ ha).double()
                T[j] += ((h.detach().float() * g).reshape(-1, hid[j]).sum(0).double()) ** 2
            used += 1
        cur[:] = [None] * NB; m.zero_grad(set_to_none=True)
    for h in hooks: h.remove()
    for p in m.parameters(): p.requires_grad_(False)
    return G, [t / max(used, 1) for t in T], used


def prune_refit(m, G, T, r, dev):
    widths, r2s = [], []
    for j, b in enumerate(m.backbone.blocks):
        H = b.mlp.fc1.out_features; k = int(round(H * (1 - r)))
        S = torch.topk(T[j], k).indices.sort().values
        w1, b1 = b.mlp.fc1.weight.detach().double(), b.mlp.fc1.bias.detach().double()
        w2, b2 = b.mlp.fc2.weight.detach().double(), b.mlp.fc2.bias.detach().double()
        Gf, Gh = G[j]; Y = torch.cat([w2.t(), b2[None]], 0)
        idx = torch.cat([S, torch.tensor([H], device=dev)])
        reg = torch.ones(len(idx), dtype=torch.float64, device=dev); reg[-1] = 0
        A, Af = Gf[idx][:, idx], Gf[idx] @ Y; scale = A.diagonal()[:-1].mean(); best = None
        sst = (Y * (Gh @ Y)).sum() - ((Gh[-1] @ Y) ** 2).sum() / Gh[-1, -1]
        for lam in LAMS:
            W = torch.linalg.solve(A + torch.diag(reg * lam * scale), Af)
            sse = (W * (Gh[idx][:, idx] @ W)).sum() - 2 * (W * (Gh[idx] @ Y)).sum() + (Y * (Gh @ Y)).sum()
            r2v = float(1 - sse / sst)
            if best is None or r2v > best[1]: best = (lam, r2v)
        Gt = Gf + Gh; A, Af = Gt[idx][:, idx], Gt[idx] @ Y; scale = A.diagonal()[:-1].mean()
        W = torch.linalg.solve(A + torch.diag(reg * best[0] * scale), Af)
        f1 = nn.Linear(w1.shape[1], k).to(dev); f2 = nn.Linear(k, w2.shape[0]).to(dev)
        f1.weight.data.copy_(w1[S].float()); f1.bias.data.copy_(b1[S].float())
        f2.weight.data.copy_(W[:-1].t().float()); f2.bias.data.copy_(W[-1].float())
        b.mlp.fc1, b.mlp.fc2 = f1, f2
        widths.append(k); r2s.append(round(best[1], 4))
    return widths, r2s


def evaluate(cfg, ckpt, split, dev):
    c = copy.deepcopy(cfg); dcfg = c.data.val if split == 'val' else c.data.test; dcfg.test_mode = True
    ds = build_dataset(dcfg); m = build_detector(c.model); wrap_fp16_model(m)
    load_checkpoint(m, ckpt, map_location='cpu', strict=True); m = MMDataParallel(m.to(dev).eval(), device_ids=[0])
    dl = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    r = ds.evaluate(single_gpu_test(m, dl), metric=['bbox', 'segm'])
    return {k: float(v) for k, v in r.items() if not k.endswith('copypaste')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('ckpt'); ap.add_argument('out_dir')
    ap.add_argument('--prune', type=float, default=0.0); ap.add_argument('--ncal', type=int, default=128)
    ap.add_argument('--nheld', type=int, default=16); ap.add_argument('--no-eval', action='store_true')
    a = ap.parse_args(); a.config, a.ckpt, a.out_dir = (os.path.abspath(x) for x in (a.config, a.ckpt, a.out_dir))
    os.chdir(DET); os.makedirs(a.out_dir, exist_ok=True); dev = torch.device('cuda')
    cfg = Config.fromfile(a.config); cfg.model.backbone.pretrained = None
    m = build_detector(cfg.model); src = load_checkpoint(m, a.ckpt, map_location='cpu', strict=True); m = m.to(dev).eval()
    n_train = sum(p.numel() for p in m.parameters())
    merge_a1(m); info = dict(src_ckpt=a.ckpt, prune=a.prune, params_trained_M=round(n_train / 1e6, 3))
    info['CLASSES'] = list(src.get('meta', {}).get('CLASSES') or [])   # stored so loaders show the class names
    if a.prune > 0:
        ds_tr = build_dataset(cfg.data.train)
        G, T, used = calibrate(m, ds_tr, a.ncal, a.nheld, dev)
        widths, r2s = prune_refit(m, G, T, a.prune, dev); info.update(ncal_used=used, mlp_hidden=widths, refit_heldout_r2=r2s)
        del G, T; torch.cuda.empty_cache()
    else:
        widths = [b.mlp.fc1.out_features for b in m.backbone.blocks]
    ecfg = Config(copy.deepcopy(cfg._cfg_dict), filename=a.config); ecfg.model.backbone.hfd_merged = True; ecfg.model.backbone.mlp_hidden = widths
    tag = f'export_a1' + (f'_prune{int(round(a.prune * 100))}' if a.prune > 0 else '')
    ck = os.path.join(a.out_dir, f'{tag}.pth'); cf = os.path.join(a.out_dir, f'{tag}.py')
    torch.save({'state_dict': {k: v.cpu() for k, v in m.state_dict().items()}, 'meta': info}, ck); ecfg.dump(cf)
    # reload check: the exported config + checkpoint must load strictly and give the same backbone outputs
    e = build_detector(ecfg.model); load_state_dict(e, torch.load(ck, map_location='cpu')['state_dict'], strict=True); e = e.to(dev).eval()
    x = torch.randn(1, 3, 512, 672, device=dev)
    with torch.no_grad(): o0, o1 = m.backbone(x), e.backbone(x)
    info['reload_max_rel_diff'] = max(float((p - q).abs().max() / (q.abs().max() + 1e-12)) for p, q in zip(o0, o1))
    info['params_exported_M'] = round(sum(p.numel() for p in e.parameters()) / 1e6, 3)
    print(tag, json.dumps({k: v for k, v in info.items() if k not in ('refit_heldout_r2',)}), flush=True)
    del m, e; torch.cuda.empty_cache()
    if not a.no_eval:
        for split in ('val', 'test'):
            t0 = time.time(); r = evaluate(ecfg, ck, split, dev); r['secs'] = round(time.time() - t0); info[split] = r
            print(tag, split, 'box', round(r['bbox_mAP'] * 100, 2), 'mask', round(r['segm_mAP'] * 100, 2), flush=True)
    json.dump(info, open(os.path.join(a.out_dir, f'{tag}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
