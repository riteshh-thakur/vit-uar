"""SUIM six-class scores of ViT-UAR, for comparison with UWSegFormer (2025) and GeoCueFormer (2026).

Those papers evaluate six SUIM classes (BW, HD, RO, WR, RI, FV); PF and SR are not scored and how their pixels are
treated is not stated. No model is retrained: the eight-class predictions of the reported checkpoints are scored as
  eight     all 8 classes (must reproduce the reported mIoU)
  six_bg    PF and SR merged into the waterbody/background class in prediction and ground truth
  six_mean  mean of the six IoUs of the eight-class evaluation (nothing merged)
Single-scale test of the reported results; one dataset-wide confusion matrix, as mmseg. GPU if visible, else CPU; one model per call.
    CUDA_VISIBLE_DEVICES= ../.env/bin/python imageresults/scripts/seg_sixclass.py tiny|small|base|large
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
out = os.path.join(ROOT, 'imageresults', 'semseg_suim', 'testset')
names = sorted(l.strip() for l in open(os.path.join(S.DATA, 'ImageSets/Segmentation/test.txt')) if l.strip())
ckpt = {'large': os.path.join(ROOT, 'outputs/suim/vit_uar_large/best_mIoU_iter_41000.pth')}.get(size) or \
    glob.glob(os.path.join(ROOT, f'outputs/suim/vit_uar_{size}/best_mIoU_iter_*.pth'))[0]
pdir = os.path.join(out, size)
os.makedirs(pdir, exist_ok=True)
todo = [n for n in names if not os.path.exists(os.path.join(pdir, n + '.png'))]
if todo:
    sys.path[:0] = [S.SEG, ROOT]
    os.chdir(S.SEG)
    import ops.modules.ms_deform_attn as MD
    from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch

    GPU = torch.cuda.is_available()

    class _CPU:
        @staticmethod
        def apply(v, s, l, loc, w, step):
            return ms_deform_attn_core_pytorch(v, s, loc, w)
    if not GPU:
        MD.MSDeformAttnFunction = _CPU
    from mmcv import Config
    from mmcv.cnn.utils import revert_sync_batchnorm
    from mmcv.runner import load_checkpoint
    from mmseg.apis import inference_segmentor
    from mmseg.models import build_segmentor
    import mmseg_custom  # noqa: F401
    import vituar.seg  # noqa: F401
    torch.set_num_threads(int(os.environ.get('THREADS', 8)))
    cfg = Config.fromfile(os.path.join(ROOT, f'configs/suim/vit_uar_upernet_{size}_512_160k_suim.py'))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    net = revert_sync_batchnorm(build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg')))
    load_checkpoint(net, ckpt, map_location='cpu', strict=True)
    net.cfg = cfg
    net.eval()
    net = net.cuda() if GPU else net
    for i, n in enumerate(todo):
        img = cv2.imread(os.path.join(S.DATA, 'Images', n + '.jpg'))
        with torch.no_grad():
            cv2.imwrite(os.path.join(pdir, n + '.png'), inference_segmentor(net, img)[0].astype(np.uint8))
        if i % 10 == 0:
            print(size, i, len(todo), flush=True)

C = np.zeros((8, 8), np.int64)
for n in names:
    p = cv2.imread(os.path.join(pdir, n + '.png'), cv2.IMREAD_UNCHANGED)
    g = cv2.imread(os.path.join(S.DATA, 'Label', n + '.png'), cv2.IMREAD_UNCHANGED)
    assert p.shape == g.shape, n
    ok = g < 8
    C += np.bincount(8 * g[ok].astype(int) + p[ok], minlength=64).reshape(8, 8)


def iou(M):
    return 100 * np.diag(M) / (M.sum(0) + M.sum(1) - np.diag(M))


I8 = iou(C)
six = [S.CLASSES.index(c) for c in ('BW', 'HD', 'WR', 'RO', 'RI', 'FV')]
m = np.array([0, 1, 0, 2, 3, 4, 5, 0])  # PF (2) and SR (7) -> background
C6 = np.zeros((6, 6), np.int64)
np.add.at(C6, (m[:, None].repeat(8, 1), m[None].repeat(8, 0)), C)
I6 = iou(C6)
r = dict(size=size, images=len(names), checkpoint=os.path.relpath(ckpt, ROOT), eight=round(float(I8.mean()), 2),
         eight_per_class={c: round(float(v), 2) for c, v in zip(S.CLASSES, I8)},
         six_bg=round(float(I6.mean()), 2), six_bg_per_class={c: round(float(v), 2) for c, v in zip(('BW+PF+SR', 'HD', 'WR', 'RO', 'RI', 'FV'), I6)},
         six_mean=round(float(I8[six].mean()), 2))
json.dump(r, open(os.path.join(out, f'{size}.json'), 'w'), indent=1)
print('RESULT', json.dumps(r), flush=True)
