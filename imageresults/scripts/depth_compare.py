"""Depth figure: every model run by us on the same FLSea test frames with its released weights (nothing is trained here).

Rows: the three frames already shown from UW-Depth's Fig. 5, then three frames chosen by a rule fixed before looking at
any result (sorted test frames: u_canyon at 1/3 and 2/3, sub_pier at 1/2).
Columns: RGB, ground truth, Depth Anything V2 (L), UniDepth V2 (L), UW-Depth (image only), ViT-Depth.
Depth colours: inferno, near = bright, linear from the frame's nearest to its farthest ground-truth depth.
    dump     ours: CUDA_VISIBLE_DEVICES= ../.env/bin/python imageresults/scripts/depth_compare.py ours
    others   <comparison-env>/bin/python imageresults/scripts/depth_compare.py dav2-l|unidepth-l|uwdepth
    draw     ../.env/bin/python imageresults/scripts/depth_compare.py draw
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
DATA = os.path.join(ROOT, 'datasets', 'FLSea-VI')
OUT = os.path.join(ROOT, 'imageresults', 'depth_flsea', 'compare')
MODELS = ['dav2-l', 'unidepth-l', 'uwdepth', 'ours']


def frames():
    s = [l.strip() for l in open(os.path.join(DATA, 'splits', 'test.txt')) if l.strip()]
    u = sorted(x for x in s if '/u_canyon/' in x)
    p = sorted(x for x in s if '/sub_pier/' in x)
    fig5 = ['canyons/u_canyon/16233045723666165', 'red_sea/sub_pier/16316027478968513', 'canyons/u_canyon/16233044627688830']
    return fig5 + [u[len(u) // 3], u[2 * len(u) // 3], p[len(p) // 2]]


def read(rel):
    site, stem = rel.rsplit('/', 1)
    rgb = cv2.imread(os.path.join(DATA, site, 'rgb', stem + '.png'))
    gt = cv2.imread(os.path.join(DATA, site, 'depth', stem + '.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    return rgb, gt


def path(model, rel):
    return os.path.join(OUT, model, rel.replace('/', '__') + '.npy')


def dump_ours():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(ROOT, 'depth'))
    os.chdir(ROOT)
    from vitdepth import build_model
    from vitdepth.data import normalize
    from vitdepth.engine import load_config, load_weights, use_cpu_deformable_attention
    use_cpu_deformable_attention()
    cfg = load_config(os.path.join(ROOT, 'depth/configs/vit_depth_tiny_flsea.py'))
    net = build_model(cfg.model, pretrained=False)
    load_weights(net, os.path.join(ROOT, 'outputs/depth/vit_depth_tiny_flsea/best.pth'))
    net.eval()
    H, W = cfg.data['input_size']
    for rel in frames():
        rgb, gt = read(rel)
        x = normalize(cv2.resize(rgb[..., ::-1].copy(), (W, H), interpolation=cv2.INTER_AREA))[None]
        with torch.no_grad():
            d = F.interpolate(net(x), size=gt.shape, mode='bilinear', align_corners=True)[0, 0].numpy()
        os.makedirs(os.path.join(OUT, 'ours'), exist_ok=True)
        np.save(path('ours', rel), d.astype(np.float32))


def dump_other(model):
    """Runs the comparison script of depth/comparisons on the listed frames only, then resizes to the ground truth."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(ROOT, 'depth', 'comparisons'))
    import common
    common.test_items = frames

    def run(name, predict, preprocess, **k):
        ds = common.Frames(frames(), preprocess)
        os.makedirs(os.path.join(OUT, model), exist_ok=True)
        for i in range(len(ds)):
            x, gt, rel = ds[i]
            with torch.no_grad():
                d = predict(x[None]).float()
            d = F.interpolate(d, size=gt.shape, mode='bilinear', align_corners=True)[0, 0].numpy()
            np.save(path(model, rel), d.astype(np.float32))
            print(model, rel, d.min(), d.max(), flush=True)
    common.run = run
    script = 'run_uwdepth.py' if model == 'uwdepth' else 'run_zeroshot.py'
    sys.argv = [script] + ([] if model == 'uwdepth' else ['--model', model]) + ['--threads', '8']
    import runpy
    runpy.run_path(os.path.join(ROOT, 'depth', 'comparisons', script), run_name='__main__')


def draw():
    stats = {}
    for rel in frames():
        rgb, gt = read(rel)
        valid = gt > 1e-3
        lo, hi = float(gt[valid].min()), float(gt[valid].max())

        def colour(v, m):
            c = cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            c[~m] = 0
            return c
        t = os.path.join(OUT, 'tiles', rel.replace('/', '__'))
        os.makedirs(t, exist_ok=True)
        every = np.ones_like(valid)
        cv2.imwrite(os.path.join(t, 'rgb.png'), rgb)
        cv2.imwrite(os.path.join(t, 'gt.png'), colour((hi - gt) / (hi - lo), valid))
        st = dict(range_m=[round(lo, 2), round(hi, 2)])
        for m in MODELS:
            d = np.load(path(m, rel))
            cv2.imwrite(os.path.join(t, m + '.png'), colour((hi - d) / (hi - lo), every))
            cv2.imwrite(os.path.join(t, m + '_err.png'), colour(np.abs(d - gt) / (hi - lo), valid))
            st[m] = dict(abs_rel=round(float(np.mean(np.abs(d - gt)[valid] / gt[valid])), 3),
                         rmse=round(float(np.sqrt(np.mean((d - gt)[valid] ** 2))), 3),
                         rmse_below5=round(float(np.sqrt(np.mean((d - gt)[valid & (gt < 5)] ** 2))), 3))
        stats[rel] = st
        print(rel, json.dumps(st))
    json.dump(stats, open(os.path.join(OUT, 'stats.json'), 'w'), indent=1)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1]
    if what == 'ours':
        dump_ours()
    elif what == 'draw':
        draw()
    else:
        dump_other(what)
