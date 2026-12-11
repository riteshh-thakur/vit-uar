"""Semantic segmentation results of ViT-UAR on the 4 SUIM test images of ViT-UWA's Fig. 4.

The 4 images were identified by matching the panels embedded in the ViT-UWA PDF against every SUIM image
(correlation >= 0.999; all four are in the 110-image test split; see ../README.md). For each image this writes:
    semseg_suim/<size>/input/<col>_<name>.png
    semseg_suim/<size>/gt_color/...      ground-truth label map in the SUIM colours (as row 2 of Fig. 4)
    semseg_suim/<size>/ours_color/...    our label map in the SUIM colours
    semseg_suim/<size>/ours_overlay/...  our label map blended over the image (opacity 0.5, as rows 3-4 of Fig. 4)
    semseg_suim/<size>/raw/...           our label map as class indices 0-7 (PNG)
    semseg_suim/<size>/figure.png        Fig. 4 layout: input / ground truth / ours (overlay), one column per image
    semseg_suim/<size>/per_image.json    per-image pixel accuracy and per-class IoU against the ground truth
Inference = the single-scale test of the reported results (sliding 512 x 512 windows, stride 341). Runs on the CPU.
Usage (from vit-uar/): CUDA_VISIBLE_DEVICES= python imageresults/scripts/seg_suim.py [--size base|large]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
SEG = os.path.join(ROOT, 'segmentation')
DATA = os.path.join(os.path.dirname(ROOT), 'data', 'SUIM')
MODELS = {
    'base': ('ViT-UAR-B', 'configs/suim/vit_uar_upernet_base_512_160k_suim.py', 'outputs/suim/vit_uar_base/best_mIoU_iter_75000.pth'),
    'large': ('ViT-UAR-L†', 'configs/suim/vit_uar_upernet_large_512_160k_suim.py', 'outputs/suim/vit_uar_large/best.pth'),
}
# columns of ViT-UWA Fig. 4, left to right
COLS = ['w_r_109_', 'f_r_446_', 'n_l_29_', 'f_r_1319_']
CLASSES = ('BW', 'HD', 'PF', 'WR', 'RO', 'RI', 'FV', 'SR')
PALETTE = np.array([[0, 0, 0], [0, 0, 255], [0, 255, 0], [0, 255, 255], [255, 0, 0], [255, 0, 255], [255, 255, 0],
                    [255, 255, 255]], np.uint8)  # RGB, the SUIM colour code


def colorize(label):
    return PALETTE[label][..., ::-1].copy()  # BGR for OpenCV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', default='base', choices=sorted(MODELS))
    ap.add_argument('--checkpoint', help='override the checkpoint path')
    args = ap.parse_args()
    name, cfg_rel, ck_rel = MODELS[args.size]
    ckpt = os.path.abspath(args.checkpoint) if args.checkpoint else os.path.join(ROOT, ck_rel)
    out = os.path.join(ROOT, 'imageresults', 'semseg_suim', args.size)
    sys.path[:0] = [SEG, ROOT]
    os.chdir(SEG)
    import ops.modules.ms_deform_attn as MD
    from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch

    class _CPU:
        @staticmethod
        def apply(v, s, l, loc, w, step):
            return ms_deform_attn_core_pytorch(v, s, loc, w)
    MD.MSDeformAttnFunction = _CPU
    from mmcv import Config
    from mmcv.cnn.utils import revert_sync_batchnorm
    from mmcv.runner import load_checkpoint
    from mmseg.apis import inference_segmentor
    from mmseg.models import build_segmentor
    import mmseg_custom  # noqa: F401
    import vituar.seg  # noqa: F401

    torch.set_num_threads(16)
    cfg = Config.fromfile(os.path.join(ROOT, cfg_rel))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = revert_sync_batchnorm(build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg')))
    load_checkpoint(model, ckpt, map_location='cpu', strict=True)
    model.cfg, model.CLASSES, model.PALETTE = cfg, CLASSES, PALETTE.tolist()
    model.eval()

    for d in ('input', 'gt_color', 'ours_color', 'ours_overlay', 'raw'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    stats, cols = {}, []
    for c, img_name in enumerate(COLS, 1):
        tag = f'{c}_{img_name}'
        img = cv2.imread(os.path.join(DATA, 'Images', img_name + '.jpg'))
        gt = cv2.imread(os.path.join(DATA, 'Label', img_name + '.png'), cv2.IMREAD_UNCHANGED)
        with torch.no_grad():
            pred = inference_segmentor(model, img)[0].astype(np.uint8)
        overlay = (0.5 * img + 0.5 * colorize(pred)).astype(np.uint8)
        cv2.imwrite(os.path.join(out, 'input', tag + '.png'), img)
        cv2.imwrite(os.path.join(out, 'gt_color', tag + '.png'), colorize(gt))
        cv2.imwrite(os.path.join(out, 'ours_color', tag + '.png'), colorize(pred))
        cv2.imwrite(os.path.join(out, 'ours_overlay', tag + '.png'), overlay)
        cv2.imwrite(os.path.join(out, 'raw', tag + '.png'), pred)
        ious = {}
        for k, cls in enumerate(CLASSES):
            inter, union = np.sum((pred == k) & (gt == k)), np.sum((pred == k) | (gt == k))
            if np.sum(gt == k) > 0:
                ious[cls] = round(float(inter / union) * 100, 2)
        stats[img_name] = dict(pixel_acc=round(float(np.mean(pred == gt)) * 100, 2), iou_present_classes=ious,
                               mean_iou_present=round(float(np.mean(list(ious.values()))), 2))
        print(f'col {c} {img_name}: pixel acc {stats[img_name]["pixel_acc"]:.1f} %, IoU {ious}', flush=True)
        size = (400, 300)
        cols.append(np.vstack([cv2.resize(x, size, interpolation=cv2.INTER_NEAREST if x is not img else cv2.INTER_AREA)
                               for x in (img, colorize(gt), overlay)]))
    cv2.imwrite(os.path.join(out, 'figure.png'), np.hstack(cols))
    json.dump(dict(model=name, checkpoint=os.path.relpath(ckpt, ROOT), images=stats), open(os.path.join(out, 'per_image.json'), 'w'), indent=1)
    print('written to', out)


if __name__ == '__main__':
    main()
