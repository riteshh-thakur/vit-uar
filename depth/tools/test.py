"""Evaluate a ViT-Depth checkpoint on FLSea-VI and compare with UW-Depth.

    python depth/tools/test.py CONFIG CHECKPOINT [--split test|val] [--flip] [--eval-size 240 320]
                               [--save-dir DIR] [--out results.json]

Without --eval-size the prediction is upsampled to the full ground-truth resolution (608 x 968). --eval-size 240 320
evaluates at UW-Depth's output resolution. All metrics are reported for the full range and for ground truth below
10 / 5 / 1 m. An exported checkpoint (depth/tools/export.py) is used with its exported config.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.engine import build_loader, compare_uwdepth, dump_json, evaluate, load_config, load_weights  # noqa: E402
from vitdepth.metrics import format_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--split', default='test')
    ap.add_argument('--flip', action='store_true', help='average with the horizontally flipped prediction')
    ap.add_argument('--eval-size', type=int, nargs=2, metavar=('H', 'W'))
    ap.add_argument('--save-dir', help='save predictions (metres, float16 .npy)')
    ap.add_argument('--out', help='write the results as JSON')
    ap.add_argument('--batch-size', type=int)
    a = ap.parse_args()
    cfg_path, ck_path = os.path.abspath(a.config), os.path.abspath(a.checkpoint)
    out = os.path.abspath(a.out) if a.out else None
    save_dir = os.path.abspath(a.save_dir) if a.save_dir else None
    os.chdir(ROOT)
    cfg = load_config(cfg_path)
    device = torch.device('cuda')
    model = build_model(cfg.model, pretrained=False).to(device)
    load_weights(model, ck_path)
    loader = build_loader(cfg, a.split, batch_size=a.batch_size)
    res = evaluate(model, loader, device, cfg.evaluation, flip=a.flip, eval_size=a.eval_size, save_dir=save_dir)
    size = 'ground-truth resolution' if a.eval_size is None else f'{a.eval_size[0]} x {a.eval_size[1]}'
    print(f'{a.split} split, {len(loader.dataset)} images, {size}, flip={a.flip}\n{format_table(res)}')
    if a.split == 'test':
        print(compare_uwdepth(res))
    if out:
        dump_json(dict(config=cfg_path, checkpoint=ck_path, split=a.split, flip=a.flip, eval_size=a.eval_size, results=res), out)


if __name__ == '__main__':
    main()
