"""AdamW with layer-wise learning-rate decay for the backbone and a higher learning rate for the new head.

Layer ids (as in the ViT-Adapter / ViT-UWA recipes): patch/position embedding 0, ViT block i -> i + 1, every adapter
module (DAM, VDCF interactions, level embedding, output norms) num_layers + 1. Backbone lr = base_lr *
decay ** (num_layers + 1 - layer_id); head lr = base_lr * head_lr_mult. No weight decay on biases, norms, layer-scale
gammas and the position / level embeddings.
Schedule: linear warm-up, then polynomial decay to min_lr_ratio * lr, updated every iteration.
"""
import math

import torch


def layer_id(name, num_layers):
    if not name.startswith('backbone.'):
        return None
    n = name[len('backbone.'):]
    if n.startswith(('pos_embed', 'patch_embed', 'cls_token')):
        return 0
    if n.startswith('blocks.'):
        return int(n.split('.')[1]) + 1
    return num_layers + 1


def build_optimizer(model, cfg):
    num_layers = len(model.backbone.blocks)
    base_lr, wd = cfg['lr'], cfg['weight_decay']
    decay, head_mult = cfg.get('layer_decay', 0.9), cfg.get('head_lr_mult', 10.0)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim == 1 or name.endswith('.bias') or any(k in name for k in ('pos_embed', 'level_embed', 'cls_token', 'gamma'))
        lid = layer_id(name, num_layers)
        scale = head_mult if lid is None else decay ** (num_layers + 1 - lid)
        key = (scale, no_wd)
        if key not in groups:
            groups[key] = dict(params=[], lr=base_lr * scale, initial_lr=base_lr * scale, weight_decay=0.0 if no_wd else wd,
                               lr_scale=scale, names=[])
        groups[key]['params'].append(p)
        groups[key]['names'].append(name)
    param_groups = [dict((k, v) for k, v in g.items() if k != 'names') for g in groups.values()]
    opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=tuple(cfg.get('betas', (0.9, 0.999))), weight_decay=wd)
    return opt, list(groups.values())


def lr_factor(it, total, warmup_iters, warmup_ratio=1e-3, power=0.9, min_ratio=0.0):
    if it < warmup_iters:
        return warmup_ratio + (1 - warmup_ratio) * it / max(1, warmup_iters)
    t = min(1.0, (it - warmup_iters) / max(1, total - warmup_iters))
    return max(min_ratio, (1 - t) ** power) if power > 0 else max(min_ratio, 0.5 * (1 + math.cos(math.pi * t)))


def set_lr(opt, factor):
    for g in opt.param_groups:
        g['lr'] = g['initial_lr'] * factor
