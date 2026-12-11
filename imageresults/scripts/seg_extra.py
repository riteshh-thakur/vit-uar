"""Extra SUIM test images for the paper: ground truth and ViT-UAR at T, S, B and L†.

Images are chosen by a rule fixed before looking at any result: the 110 test images sorted by name, positions N/4, N/2
and 3N/4. Single-scale test of the reported results (512 x 512 windows, stride 341). Runs on the CPU, one model per call.
    CUDA_VISIBLE_DEVICES= ../.env/bin/python imageresults/scripts/seg_extra.py tiny|small|base|large
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_suim as S  # noqa: E402

size = sys.argv[1]
out = os.path.join(ROOT, 'imageresults', 'semseg_suim', 'extra')
names = sorted(l.strip() for l in open(os.path.join(S.DATA, 'ImageSets/Segmentation/test.txt')) if l.strip())
rule = [names[k * len(names) // 4] for k in (1, 2, 3)]
ckpt = {'large': 'outputs/suim/vit_uar_large/best_mIoU_iter_41000.pth'}.get(size) or \
    glob.glob(os.path.join(ROOT, f'outputs/suim/vit_uar_{size}/best_mIoU_iter_*.pth'))[0]
ckpt = os.path.join(ROOT, ckpt)
sys.path[:0] = [S.SEG, ROOT]
os.chdir(S.SEG)
import ops.modules.ms_deform_attn as MD  # noqa: E402
from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch  # noqa: E402


class _CPU:
    @staticmethod
    def apply(v, s, l, loc, w, step):
        return ms_deform_attn_core_pytorch(v, s, loc, w)


MD.MSDeformAttnFunction = _CPU
from mmcv import Config  # noqa: E402
from mmcv.cnn.utils import revert_sync_batchnorm  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmseg.apis import inference_segmentor  # noqa: E402
from mmseg.models import build_segmentor  # noqa: E402
import mmseg_custom  # noqa: E402,F401
import vituar.seg  # noqa: E402,F401

torch.set_num_threads(int(os.environ.get('THREADS', 8)))
cfg = Config.fromfile(os.path.join(ROOT, f'configs/suim/vit_uar_upernet_{size}_512_160k_suim.py'))
cfg.model.pretrained = None
cfg.model.train_cfg = None
net = revert_sync_batchnorm(build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg')))
load_checkpoint(net, ckpt, map_location='cpu', strict=True)
net.cfg, net.CLASSES, net.PALETTE = cfg, S.CLASSES, S.PALETTE.tolist()
net.eval()
for d in ('input', 'gt', size):
    os.makedirs(os.path.join(out, d), exist_ok=True)
stats = {}
for nm in rule:
    img = cv2.imread(os.path.join(S.DATA, 'Images', nm + '.jpg'))
    gt = cv2.imread(os.path.join(S.DATA, 'Label', nm + '.png'), cv2.IMREAD_UNCHANGED)
    with torch.no_grad():
        pred = inference_segmentor(net, img)[0].astype(np.uint8)
    cv2.imwrite(os.path.join(out, 'input', nm + '.png'), img)
    cv2.imwrite(os.path.join(out, 'gt', nm + '.png'), S.colorize(gt))
    cv2.imwrite(os.path.join(out, size, nm + '.png'), S.colorize(pred))
    iou = {c: round(100 * float(np.sum((pred == k) & (gt == k)) / np.sum((pred == k) | (gt == k))), 1)
           for k, c in enumerate(S.CLASSES) if np.any(gt == k)}
    stats[nm] = dict(pixel_acc=round(100 * float(np.mean(pred == gt)), 1), iou=iou,
                     false_classes={c: round(100 * float(np.mean(pred == k)), 1) for k, c in enumerate(S.CLASSES)
                                    if np.any(pred == k) and not np.any(gt == k)})
    print(size, nm, img.shape[:2], stats[nm], flush=True)
json.dump(stats, open(os.path.join(out, f'stats_{size}.json'), 'w'), indent=1)
