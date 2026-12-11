"""Shared evaluation for the comparison models: the same FLSea-VI test list, ground truth and DepthEvaluator as ViT-Depth.

No comparison model is trained here: each one is run with the weights its authors released. Every prediction (metres) is
scored at the full ground-truth resolution (608 x 968) and at 240 x 320, exactly as in vitdepth/engine.py.
"""
import importlib.util
import json
import os
import pickle
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
DATA = os.path.join(ROOT, 'datasets', 'FLSea-VI')
OUT = os.path.join(ROOT, 'outputs', 'comparisons_depth')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'depth', 'vitdepth', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


metrics, data = _load('metrics'), _load('data')


def test_items():
    with open(os.path.join(DATA, 'splits', 'test.txt')) as f:
        return [l.strip() for l in f if l.strip()]


class Frames(torch.utils.data.Dataset):
    """rgb: RGB uint8 (608, 968, 3); preprocess(rgb) -> network input tensor; depth in metres."""

    def __init__(self, items, preprocess):
        self.items, self.preprocess = items, preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        site, stem = self.items[i].rsplit('/', 1)
        rgb = data.read_rgb(os.path.join(DATA, site, 'rgb', stem + '.png'))
        depth = data.read_depth(os.path.join(DATA, site, 'depth', stem + '.png'))
        return self.preprocess(rgb), torch.from_numpy(depth), self.items[i]


def run(name, predict, preprocess, batch_size=8, workers=8, every=1, start=0, pred_dir=None, note=''):
    """predict(batch) -> (N, 1, h, w) metres. Evaluates test images start, start + every, ...; parts with every > 1 are
    combined afterwards by merge.py."""
    items = test_items()[start::every]
    loader = torch.utils.data.DataLoader(Frames(items, preprocess), batch_size=batch_size, num_workers=workers)
    cfg = dict(ranges=[None, 10, 5, 1], min_depth=1e-3, edge_thresh=0.05, edge_dilate=2)
    ev = {'gt_resolution': metrics.DepthEvaluator(**cfg), '240x320': metrics.DepthEvaluator(**cfg)}
    t0 = time.time()
    for n, (x, gt, names) in enumerate(loader):
        with torch.no_grad():
            pred = predict(x.to(DEVICE)).float()
        gt = gt[:, None].to(DEVICE)
        full = F.interpolate(pred, size=gt.shape[-2:], mode='bilinear', align_corners=True)
        small = F.interpolate(pred, size=(240, 320), mode='bilinear', align_corners=True)
        gts = F.interpolate(gt, size=(240, 320), mode='nearest')
        for b, nm in enumerate(names):
            ev['gt_resolution'].update(full[b, 0], gt[b, 0], nm)
            ev['240x320'].update(small[b, 0], gts[b, 0], nm)
            if pred_dir:
                p = os.path.join(pred_dir, nm + '.npy')
                os.makedirs(os.path.dirname(p), exist_ok=True)
                np.save(p, pred[b, 0].cpu().numpy().astype(np.float16))
        if (n + 1) % 20 == 0:
            print(f'{name}: {(n + 1) * batch_size}/{len(items)}  {time.time() - t0:.0f}s', flush=True)
    tag = name if every == 1 else f'{name}_part{start}of{every}'
    if every > 1:
        os.makedirs(os.path.join(OUT, 'parts'), exist_ok=True)
        with open(os.path.join(OUT, 'parts', tag + '.pkl'), 'wb') as f:
            pickle.dump(dict(name=name, note=note, start=start, every=every, n=len(items),
                             ev={k: e.__dict__ for k, e in ev.items()}), f)
        print(f'{tag}: part saved, {len(items)} images, {time.time() - t0:.0f}s', flush=True)
        return
    write(name, note, len(items), ev)


def write(tag, note, images, ev):
    res = {k: e.result() for k, e in ev.items()}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, tag + '.json'), 'w') as f:
        json.dump(dict(model=tag, note=note, images=images, results=res), f, indent=1)
    txt = f'{tag}: {note}, {images} images\n' + '\n\n'.join(f'== {k}\n{metrics.format_table(r)}' for k, r in res.items()) + '\n'
    with open(os.path.join(OUT, tag + '.txt'), 'w') as f:
        f.write(txt)
    print(txt, flush=True)
