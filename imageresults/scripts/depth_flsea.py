"""Depth results of ViT-Depth on the 6 FLSea frames of UW-Depth's Fig. 5 (Ebner et al., ICRA 2024).

The 6 frames were identified by matching the RGB and ground-truth tiles of UW-Depth's Fig. 5 against all 20,493
FLSea-VI frames (RGB correlation 0.95-0.99 and ground-truth correlation 0.91-0.98; all six are in the test sites
u_canyon and sub_pier; see ../README.md). Layout and colours follow UW-Depth's figure: RGB input, ground-truth depth,
predicted depth and absolute error; inferno colour map with near = bright, black = no ground truth.

Colour scale = UW-Depth's own, recovered from their figure: reading their ground-truth tiles back through the inferno
colour map and regressing on the true depth gives a linear map from the frame's minimum ground-truth depth (brightest)
to its maximum (darkest), R^2 0.96-0.999 in all six columns. Our prediction is drawn on the same per-frame scale, so it
can be compared tile by tile with theirs; the absolute error is drawn as |error| / (max - min) of the same frame.
Raw predictions are saved too, to re-render at any scale.
Writes depth_flsea/:
    input/, gt/, ours/, error/     colour tiles at the native 968 x 608 resolution
    uwdepth_layout/                the same tiles at 320 x 240 (UW-Depth's tile shape) to paste into their figure
    raw/<col>_<frame>.npy          our depth in metres (608 x 968, float32)
    figure.png                     4 rows x 6 columns, as UW-Depth's Fig. 5
    per_image.json                 AbsRel, RMSE, RMSE log, d1 per frame (valid pixels, full resolution)
Runs on the CPU. Usage (from vit-uar/): CUDA_VISIBLE_DEVICES= python imageresults/scripts/depth_flsea.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
sys.path.insert(0, os.path.join(ROOT, 'depth'))
from vitdepth import build_model  # noqa: E402
from vitdepth.data import normalize, read_depth, read_rgb  # noqa: E402
from vitdepth.engine import load_config, load_weights, use_cpu_deformable_attention  # noqa: E402

DATA = os.path.join(ROOT, 'datasets', 'FLSea-VI')
CONFIG = os.path.join(ROOT, 'depth/configs/vit_depth_tiny_flsea.py')
CKPT = os.path.join(ROOT, 'outputs/depth/vit_depth_tiny_flsea/best.pth')
OUT = os.path.join(ROOT, 'imageresults', 'depth_flsea')
# columns of UW-Depth Fig. 5, left to right
FRAMES = ['canyons/u_canyon/16233045723666165', 'red_sea/sub_pier/16316027478968513', 'canyons/u_canyon/16233044627688830',
          'canyons/u_canyon/16233046014806035', 'red_sea/sub_pier/16316026490786834', 'red_sea/sub_pier/16316026858052969']


def colour(v, valid):
    """v in [0, 1] (1 = bright), inferno; invalid pixels black."""
    c = cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    c[~valid] = 0
    return c


def main():
    os.chdir(ROOT)
    use_cpu_deformable_attention()
    torch.set_num_threads(16)
    cfg = load_config(CONFIG)
    model = build_model(cfg.model, pretrained=False)
    load_weights(model, CKPT)
    model.eval()
    H, W = cfg.data['input_size']
    for d in ('input', 'gt', 'ours', 'error', 'uwdepth_layout', 'raw'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    stats, tiles = {}, []
    for c, rel in enumerate(FRAMES, 1):
        site, stem = rel.rsplit('/', 1)
        tag = f'{c}_{stem}'
        rgb = read_rgb(os.path.join(DATA, site, 'rgb', stem + '.png'))
        gt = read_depth(os.path.join(DATA, site, 'depth', stem + '.png'))
        x = normalize(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA))[None]
        with torch.no_grad():
            pred = model(x)
        pred = F.interpolate(pred, size=gt.shape, mode='bilinear', align_corners=True)[0, 0].numpy()
        np.save(os.path.join(OUT, 'raw', tag + '.npy'), pred.astype(np.float32))
        valid = gt > 1e-3
        dmin, dmax = float(gt[valid].min()), float(gt[valid].max())
        span = dmax - dmin
        err = np.abs(pred - gt)
        panels = dict(input=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gt=colour((dmax - gt) / span, valid),
                      ours=colour((dmax - pred) / span, np.ones_like(valid)), error=colour(err / span, valid))
        for k, im in panels.items():
            cv2.imwrite(os.path.join(OUT, k, tag + '.png'), im)
            cv2.imwrite(os.path.join(OUT, 'uwdepth_layout', f'{tag}_{k}.png'), cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA))
        tiles.append([cv2.resize(panels[k], (320, 240), interpolation=cv2.INTER_AREA) for k in ('input', 'gt', 'ours', 'error')])
        p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
        stats[rel] = dict(abs_rel=round(float(np.mean(np.abs(p - g) / g)), 4), rmse=round(float(np.sqrt(np.mean((p - g) ** 2))), 4),
                          rmse_log=round(float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))), 4),
                          d1=round(float(np.mean(np.maximum(p / g, g / p) < 1.25)), 4),
                          valid_pixels=round(float(valid.mean()), 3), colour_scale_m=[round(dmin, 2), round(dmax, 2)])
        print(f'col {c} {rel}: {stats[rel]}', flush=True)
    grid = np.vstack([np.hstack([t[r] for t in tiles]) for r in range(4)])
    cv2.imwrite(os.path.join(OUT, 'figure.png'), grid)
    json.dump(dict(model='ViT-Depth (ViT-UAR-T + DPT head)', checkpoint=os.path.relpath(CKPT, ROOT), frames=stats),
              open(os.path.join(OUT, 'per_image.json'), 'w'), indent=1)
    print('written to', OUT)


if __name__ == '__main__':
    main()
