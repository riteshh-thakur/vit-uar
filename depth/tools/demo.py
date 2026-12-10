"""ViT-Depth demo: underwater image(s) in -> metric depth maps out.

For each image: <name>_depth.png (colour map, near = bright, fixed scale 0..--max-vis metres, with the input image
on the left) and <name>_depth_mm.png (16-bit depth in millimetres).

    python depth/tools/demo.py --config CONFIG --checkpoint CKPT --input image_or_folder [--out-dir demo_depth]
                               [--max-vis 10] [--device cuda]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vitdepth import ROOT, build_model  # noqa: E402
from vitdepth.data import normalize  # noqa: E402
from vitdepth.engine import load_config, load_weights, predict, use_cpu_deformable_attention  # noqa: E402

EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--out-dir', default='demo_depth')
    ap.add_argument('--max-vis', type=float, default=10.0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    cfg_p, ck_p, inp, out = (os.path.abspath(p) for p in (a.config, a.checkpoint, a.input, a.out_dir))
    os.chdir(ROOT)
    if a.device == 'cpu':
        use_cpu_deformable_attention()
    cfg = load_config(cfg_p)
    dev = torch.device(a.device)
    model = build_model(cfg.model, pretrained=False)
    load_weights(model, ck_p)
    model = model.to(dev).eval()
    H, W = cfg.data['input_size']
    files = [inp] if os.path.isfile(inp) else sorted(f for f in glob.glob(os.path.join(inp, '*')) if f.lower().endswith(EXT))
    os.makedirs(out, exist_ok=True)
    for f in files:
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print('skip', f)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = normalize(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA))[None].to(dev)
        d = predict(model, x)
        d = F.interpolate(d, size=rgb.shape[:2], mode='bilinear', align_corners=True)[0, 0].cpu().numpy()
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(out, f'{name}_depth_mm.png'), np.clip(d * 1000, 0, 65535).astype(np.uint16))
        vis = cv2.applyColorMap((255 * (1 - np.clip(d / a.max_vis, 0, 1))).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(os.path.join(out, f'{name}_depth.png'), np.hstack([bgr, vis]))
        print(f'{name}: depth {d.min():.2f}-{d.max():.2f} m, median {np.median(d):.2f} m')
    print('written to', out)


if __name__ == '__main__':
    main()
