"""Train ViT-Depth on FLSea-VI (single GPU).

    python depth/tools/train.py depth/configs/vit_depth_tiny_flsea.py [--work-dir DIR] [--seed N]
                                [--max-iters N --val-items N]   (short smoke run)
                                [--cfg-options key=value ...]

Writes to work_dirs/<config name>/ (or --work-dir): train.log, val.jsonl (one line per validation),
last.pth (model + optimiser state, used to resume automatically), best.pth (best validation checkpoint),
and after training test_results.json / test_results.txt for best.pth and last.pth on the test sites.
"""
import argparse
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.engine import (build_loader, compare_uwdepth, dump_json, evaluate, load_config,  # noqa: E402
                             load_weights, save_checkpoint)
from vitdepth.losses import DepthLoss  # noqa: E402
from vitdepth.metrics import LOWER_IS_BETTER, format_table  # noqa: E402
from vitdepth.optim import build_optimizer, lr_factor, set_lr  # noqa: E402


def parse_options(opts):
    out = {}
    for o in opts or []:
        k, v = o.split('=', 1)
        try:
            v = eval(v, {}, {})
        except Exception:
            pass
        out[k] = v
    return out


def get_logger(path):
    log = logging.getLogger('vitdepth')
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter('%(asctime)s %(message)s', '%Y-%m-%d %H:%M:%S')
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def run_test(model, cfg, device, ckpt_name, log):
    out = {}
    loader = build_loader(cfg, 'test')
    for size in cfg.test.get('eval_sizes', [None]):
        key = 'gt_resolution' if size is None else f'{size[0]}x{size[1]}'
        res = evaluate(model, loader, device, cfg.evaluation, flip=cfg.test.get('flip', False), eval_size=size,
                       amp=cfg.train.get('fp16', True))
        out[key] = res
        log.info(f'TEST {ckpt_name} ({key}, flip={cfg.test.get("flip", False)})\n{format_table(res)}\n{compare_uwdepth(res)}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--work-dir')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--max-iters', type=int, help='stop after N iterations (smoke run)')
    ap.add_argument('--val-items', type=int, help='validate on the first N validation images only (smoke run)')
    ap.add_argument('--no-test', action='store_true')
    ap.add_argument('--cfg-options', nargs='+')
    ap.add_argument('--device', default='cuda', help="'cpu' only for a dry run of the code (fp16 off, slow)")
    ap.add_argument('--mem-cap-gb', type=float, help='hard cap on this process\'s GPU memory (when sharing a GPU)')
    a = ap.parse_args()

    cfg_path = os.path.abspath(a.config)
    os.chdir(ROOT)  # relative paths in the config start at the repository root
    cfg = load_config(cfg_path, parse_options(a.cfg_options))
    work = os.path.abspath(a.work_dir or os.path.join(ROOT, 'work_dirs', os.path.splitext(os.path.basename(cfg_path))[0]))
    os.makedirs(work, exist_ok=True)
    log = get_logger(os.path.join(work, 'train.log'))
    cfg.dump(os.path.join(work, os.path.basename(cfg_path)))
    seed = a.seed if a.seed is not None else cfg.train.get('seed', 0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    # cuDNN autotuning can request multi-GB workspaces; off when the GPU is shared under a memory cap
    torch.backends.cudnn.benchmark = not a.mem_cap_gb
    device = torch.device(a.device)
    if a.device == 'cuda' and a.mem_cap_gb:
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gb / total_gb), 0)
    if a.device == 'cpu':
        from vitdepth.engine import use_cpu_deformable_attention
        use_cpu_deformable_attention()
        cfg.train['fp16'] = False

    train_loader = build_loader(cfg, 'train', train=True)
    val_loader = build_loader(cfg, 'val', max_items=a.val_items)
    model = build_model(cfg.model).to(device)
    n_bb = sum(p.numel() for p in model.backbone.parameters()) / 1e6
    n_hd = sum(p.numel() for p in model.head.parameters()) / 1e6
    log.info(f'config {cfg_path}\nwork dir {work}\nseed {seed}\nparams: backbone {n_bb:.3f}M, head {n_hd:.3f}M, total {n_bb + n_hd:.3f}M')
    log.info(f'train {len(train_loader.dataset)} images ({len(train_loader)} it/epoch), val {len(val_loader.dataset)}')

    opt, groups = build_optimizer(model, cfg.optimizer)
    log.info('param groups: ' + ', '.join(f"lr x{g['lr_scale']:.3g} wd {g['weight_decay']} ({len(g['params'])})" for g in groups))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.get('fp16', True))
    criterion = DepthLoss(**cfg.loss)
    epochs, it_per_epoch = cfg.schedule['epochs'], len(train_loader)
    total = a.max_iters or epochs * it_per_epoch
    sel, lower = cfg.train.get('select_metric', 'abs_rel'), cfg.train.get('select_metric', 'abs_rel') in LOWER_IS_BETTER
    best, start_epoch, it = None, 0, 0

    last_p, best_p = os.path.join(work, 'last.pth'), os.path.join(work, 'best.pth')
    if os.path.exists(last_p) and not a.max_iters:
        _, ck = load_weights(model, last_p)
        opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler'])
        start_epoch, it, best = ck['epoch'], ck['iter'], ck.get('best')
        log.info(f'resumed from {last_p}: epoch {start_epoch}, iteration {it}, best {sel} {best}')

    min_d, max_d = cfg.data.get('min_depth', 1e-3), cfg.data.get('max_depth', 20.0)
    t_start, t_last = time.time(), time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        run = {}
        for batch in train_loader:
            if it >= total:
                break
            set_lr(opt, lr_factor(it, total, cfg.schedule['warmup_iters'], cfg.schedule.get('warmup_ratio', 1e-3),
                                  cfg.schedule.get('power', 0.9), cfg.schedule.get('min_lr_ratio', 0.0)))
            img = batch['img'].to(device, non_blocking=True)
            gt = batch['depth'].to(device, non_blocking=True)
            mask = (gt > min_d) & (gt <= max_d)
            with torch.cuda.amp.autocast(enabled=cfg.train.get('fp16', True)):
                pred = model(img)
            losses = criterion(pred, gt, mask)
            if not torch.isfinite(losses['loss']):
                log.info(f'non-finite loss at iteration {it}; batch skipped')
                opt.zero_grad(set_to_none=True); it += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses['loss']).backward()
            if cfg.train.get('clip_grad'):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train['clip_grad'])
            scaler.step(opt); scaler.update()
            for k, v in losses.items():
                run[k] = run.get(k, 0.0) + float(v)
            it += 1
            li = cfg.train.get('log_interval', 50)
            if it % li == 0:
                dt = (time.time() - t_last) / li; t_last = time.time()
                eta = (total - it) * dt / 3600
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else 0.0
                head_lr = max(g['lr'] for g in opt.param_groups)
                log.info(f'epoch {epoch + 1}/{epochs} iter {it}/{total} ' + ' '.join(f'{k} {v / li:.4f}' for k, v in run.items())
                         + f' lr_head {head_lr:.2e} {dt:.3f}s/it eta {eta:.2f}h mem {mem:.1f}G')
                run = {}
        done = epoch + 1
        if it >= total or done % cfg.train.get('val_interval', 1) == 0:
            res = evaluate(model, val_loader, device, cfg.evaluation, amp=cfg.train.get('fp16', True))
            score = res['full'][sel]
            improved = best is None or (score < best if lower else score > best)
            log.info(f'VAL epoch {done} iter {it}\n{format_table(res)}\n{sel} {score:.4f} (best {best}){" NEW BEST" if improved else ""}')
            with open(os.path.join(work, 'val.jsonl'), 'a') as f:
                f.write(json.dumps(dict(epoch=done, iter=it, **res)) + '\n')
            if improved:
                best = score
                save_checkpoint(best_p, model, epoch=done, iter=it, val=res, config=cfg.pretty_text)
        save_checkpoint(last_p, model, optimizer=opt.state_dict(), scaler=scaler.state_dict(), epoch=done, iter=it,
                        best=best, config=cfg.pretty_text)
        if it >= total:
            break
    log.info(f'training finished: {it} iterations in {(time.time() - t_start) / 3600:.2f} h, best val {sel} {best}')

    if not a.no_test:
        results = {}
        for name, path in (('best', best_p), ('last', last_p)):
            if os.path.exists(path):
                load_weights(model, path)
                results[name] = run_test(model, cfg, device, name, log)
        dump_json(results, os.path.join(work, 'test_results.json'))
        with open(os.path.join(work, 'test_results.txt'), 'w') as f:
            for name, r in results.items():
                for key, res in r.items():
                    f.write(f'== {name} checkpoint, {key}\n{format_table(res)}\n{compare_uwdepth(res)}\n\n')
        log.info(f'test results written to {work}/test_results.txt')
    open(os.path.join(work, 'DONE'), 'w').close()


if __name__ == '__main__':
    main()
