"""Shared helpers: config loading, data loaders, evaluation, checkpoints, the CPU fallback for deformable attention,
and the published target numbers."""
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import ROOT
from .data import FLSeaDepth
from .metrics import DepthEvaluator

# UW-Depth (Ebner et al., ICRA 2024), Table I, FLSea test sites u_canyon + sub_pier, RGB only (0 sparse priors).
# Columns: RMSE (m), RMSE log, RMSE SILog, MARE (= abs_rel). 15.6M parameters.
UWDEPTH_RGB_ONLY = {
    'full': dict(rmse=0.596, rmse_log=0.171, silog=0.127, abs_rel=0.137),
    '<5m': dict(rmse=0.390, rmse_log=0.157, silog=0.102, abs_rel=0.134),
    '<1m': dict(rmse=0.263, rmse_log=0.254, silog=0.049, abs_rel=0.281),
}


def load_config(path, options=None):
    from mmcv import Config
    cfg = Config.fromfile(path)
    if options:
        cfg.merge_from_dict(options)
    return cfg


def data_root(cfg):
    r = cfg.data['root']
    return r if os.path.isabs(r) else os.path.join(ROOT, r)


def build_loader(cfg, split, train=False, batch_size=None, max_items=None, shuffle=None):
    d = cfg.data
    ds = FLSeaDepth(data_root(cfg), d[f'{split}_split'] if f'{split}_split' in d else split, input_size=d['input_size'],
                    train=train, aug=d.get('aug'), max_items=max_items)
    bs = batch_size or (d['batch_size'] if train else d.get('eval_batch_size', 4))
    return DataLoader(ds, batch_size=bs, shuffle=train if shuffle is None else shuffle, drop_last=train,
                      num_workers=d.get('workers', 8), pin_memory=True, persistent_workers=train and d.get('workers', 8) > 0)


@torch.no_grad()
def predict(model, img, flip=False, amp=True):
    with torch.cuda.amp.autocast(enabled=amp and img.is_cuda):
        pred = model(img).float()
        if flip:
            pred = 0.5 * (pred + torch.flip(model(torch.flip(img, dims=[3])).float(), dims=[3]))
    return pred


@torch.no_grad()
def evaluate(model, loader, device, eval_cfg, flip=False, eval_size=None, save_dir=None, amp=True, log_every=0, log=print):
    """Predictions are upsampled (bilinear) to the ground-truth resolution, or both are resized to eval_size (H, W):
    the prediction bilinearly and the ground truth with nearest neighbour (UW-Depth predicts at 320 x 240)."""
    model.eval()
    ev = DepthEvaluator(ranges=eval_cfg.get('ranges', (None, 10, 5, 1)), min_depth=eval_cfg.get('min_depth', 1e-3),
                        max_pred=eval_cfg.get('max_pred'), edge_thresh=eval_cfg.get('edge_thresh', 0.05),
                        edge_dilate=eval_cfg.get('edge_dilate', 2))
    for n, batch in enumerate(loader):
        img, gt = batch['img'].to(device, non_blocking=True), batch['depth'].to(device, non_blocking=True)
        pred = predict(model, img, flip=flip, amp=amp)
        if eval_size is not None:
            pred = F.interpolate(pred, size=tuple(eval_size), mode='bilinear', align_corners=True)
            gt = F.interpolate(gt, size=tuple(eval_size), mode='nearest')
        else:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode='bilinear', align_corners=True)
        for b in range(pred.shape[0]):
            ev.update(pred[b, 0], gt[b, 0], batch['name'][b])
            if save_dir:
                out = os.path.join(save_dir, batch['name'][b] + '.npy')
                os.makedirs(os.path.dirname(out), exist_ok=True)
                import numpy as np
                np.save(out, pred[b, 0].cpu().numpy().astype(np.float16))
        if log_every and (n + 1) % log_every == 0:
            log(f'  eval {n + 1}/{len(loader)}')
    return ev.result()


def compare_uwdepth(res):
    lines = ['Comparison with UW-Depth (RGB only, Table I): ours / theirs (lower is better)']
    for rng, ref in UWDEPTH_RGB_ONLY.items():
        if rng not in res or not res[rng].get('images'):
            continue
        cells = [f'{k} {res[rng][k]:.3f} / {v:.3f}{" *" if res[rng][k] < v else ""}' for k, v in ref.items()]
        lines.append(f'  {rng:>5}: ' + ',  '.join(cells))
    lines.append('  (* = better than UW-Depth)')
    return '\n'.join(lines)


def save_checkpoint(path, model, **extra):
    tmp = path + '.tmp'
    torch.save(dict(model=model.state_dict(), **extra), tmp)
    os.replace(tmp, path)


def load_weights(model, path, strict=True):
    ck = torch.load(path, map_location='cpu')
    sd = ck.get('model', ck.get('state_dict', ck))
    return model.load_state_dict(sd, strict=strict), ck


def use_cpu_deformable_attention():
    """Route MSDeformAttn through its PyTorch implementation (for CPU checks without the CUDA extension)."""
    import ops.modules.ms_deform_attn as MD
    from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch

    class _F:
        @staticmethod
        def apply(v, s, l, loc, w, step):
            return ms_deform_attn_core_pytorch(v, s, loc, w)
    MD.MSDeformAttnFunction = _F


def dump_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)
