"""ViT-UAR demo (instance segmentation): underwater image(s) in -> image(s) with masks, boxes and labels out.

For each input image it writes <name>_result.png (class-coloured masks, white contours, boxes, "class score" labels)
and <name>_result.json (class, score, box). The class names come from the config's test dataset (USIS10K or UIIS).

Usage:
  python tools/demo_det.py --config configs/usis10k/vit_uar_tiny_3x_usis10k.py --checkpoint path/to/checkpoint.pth \
         --input image.jpg|folder --out-dir demo_out [--thr 0.5] [--device cuda:0]
Only the trained checkpoint is needed; the ImageNet pretraining weights are not used for inference.
"""
import argparse, glob, json, os, sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = os.path.join(ROOT, 'detection')
sys.path[:0] = [DET, ROOT]
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
# RGB colours per class name (USIS10K and UIIS use the same seven names in different orders)
MASK = {'wrecks/ruins': (208, 59, 32), 'fish': (200, 60, 30), 'reefs': (240, 160, 20), 'aquatic plants': (40, 170, 60),
        'human divers': (20, 10, 150), 'robots': (150, 60, 200), 'sea-floor': (0, 140, 140)}
BOX = {'wrecks/ruins': (200, 30, 60), 'fish': (210, 40, 40), 'reefs': (200, 130, 0), 'aquatic plants': (30, 140, 50),
       'human divers': (40, 70, 120), 'robots': (120, 40, 170), 'sea-floor': (0, 110, 110)}


def draw(img_rgb, result, classes, thr, alpha=0.85):
    out = img_rgb.astype(np.float32).copy()
    bboxes, segms = result if isinstance(result, tuple) else (result, None)
    dets = [(float(b[4]), c, b[:4], m) for c, (bb, sg) in enumerate(zip(bboxes, segms)) for b, m in zip(bb, sg) if b[4] >= thr]
    dets.sort(key=lambda d: -(d[2][2] - d[2][0]) * (d[2][3] - d[2][1]))  # large first, small drawn on top
    for s, c, b, m in dets:
        m = m.astype(bool)
        out[m] = (1 - alpha) * out[m] + alpha * np.array(MASK.get(classes[c], (255, 0, 0)), np.float32)
    out = out.clip(0, 255).astype(np.uint8)
    for s, c, b, m in dets:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    for s, c, b, m in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX.get(classes[c], (255, 0, 0)), 2, lineType=cv2.LINE_AA)
        label = f'{classes[c]} {s:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1, th + 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), (0, 0, 0), -1)
        cv2.putText(out, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out, [dict(cls=classes[c], score=round(s, 3), box_xyxy=[round(float(v), 1) for v in b]) for s, c, b, _ in dets]


def main():
    ap = argparse.ArgumentParser(description='ViT-UAR underwater instance segmentation demo')
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--input', required=True, help='image file or folder of images')
    ap.add_argument('--out-dir', default='demo_out')
    ap.add_argument('--thr', type=float, default=0.5, help='score threshold')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    cfg_path, ck_path, inp, out_dir = (os.path.abspath(p) for p in (a.config, a.checkpoint, a.input, a.out_dir))
    os.chdir(DET)
    from mmcv import Config
    from mmdet.apis import inference_detector, init_detector
    from mmdet.datasets import DATASETS
    import mmdet_custom  # noqa: F401
    import vituar.det  # noqa: F401

    cfg = Config.fromfile(cfg_path)
    cfg.model.backbone.pretrained = None
    model = init_detector(cfg, ck_path, device=a.device)
    classes = model.CLASSES if getattr(model, 'CLASSES', None) and len(model.CLASSES) == 7 \
        else DATASETS.get(cfg.data.test.type).CLASSES
    files = [inp] if os.path.isfile(inp) else sorted(f for f in glob.glob(os.path.join(inp, '*')) if f.lower().endswith(IMG_EXT))
    if not files:
        sys.exit(f'no images found at {inp}')
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print('skip (unreadable):', f)
            continue
        vis, dets = draw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), inference_detector(model, bgr), classes, a.thr)
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(out_dir, f'{name}_result.png'), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        json.dump(dets, open(os.path.join(out_dir, f'{name}_result.json'), 'w'), indent=1)
        print(f'{name}: {len(dets)} instance(s)', ', '.join(f"{d['cls']} {d['score']}" for d in dets))
    print('results written to', out_dir)


if __name__ == '__main__':
    main()
