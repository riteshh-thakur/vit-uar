"""Instance segmentation results of ViT-UAR-B† on the 8 USIS10K test images of ViT-UWA's Fig. 5.

The 8 images were identified by matching the panels embedded in the ViT-UWA PDF against every USIS10K image
(correlation >= 0.999; see ../README.md). For each image this writes, in the row order of Fig. 5:
    detection_usis10k/input/<row>_<name>.png    the input image
    detection_usis10k/gt/<row>_<name>.png       ground truth, drawn with the same renderer
    detection_usis10k/ours/<row>_<name>.png     ViT-UAR-B† prediction (score >= 0.3, as mmdet's default display)
    detection_usis10k/raw/<row>_<name>.json     all detections with score >= 0.05 (boxes, classes, scores)
    detection_usis10k/rows/<row>_<name>.png     input | ground truth | ours
    detection_usis10k/grid.png                  all 8 rows
Drawing: mmdet's imshow_det_bboxes with the USIS10K class palette, as in ViT-UWA's figure. Runs on the CPU.
Usage (from vit-uar/): CUDA_VISIBLE_DEVICES= python imageresults/scripts/det_usis10k.py [--thr 0.3]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
DET = os.path.join(ROOT, 'detection')
OUT = os.path.join(ROOT, 'imageresults', 'detection_usis10k')
DATA = os.path.join(os.path.dirname(ROOT), 'data', 'USIS10K')
CONFIG = os.path.join(ROOT, 'configs/usis10k/vit_uar_base_3x_usis10k.py')
CKPT = os.path.join(ROOT, 'outputs/usis10k/vit_uar_base_augreg/best_bbox_mAP_epoch_36.pth')
# rows of ViT-UWA Fig. 5, top to bottom
ROWS = ['test_01002', 'test_00054', 'test_00159', 'test_00389', 'test_01375', 'test_00038', 'test_00642', 'test_00161']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=float, default=0.3)
    args = ap.parse_args()
    sys.path[:0] = [DET, ROOT]
    os.chdir(DET)
    import ops.modules.ms_deform_attn as MD
    from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch

    class _CPU:
        @staticmethod
        def apply(v, s, l, loc, w, step):
            return ms_deform_attn_core_pytorch(v, s, loc, w)
    MD.MSDeformAttnFunction = _CPU
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.apis import inference_detector
    from mmdet.core.visualization import imshow_det_bboxes
    from mmdet.datasets.usis import USISDataset
    from mmdet.models import build_detector
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    import mmdet_custom  # noqa: F401
    import vituar.det  # noqa: F401

    torch.set_num_threads(16)
    cfg = Config.fromfile(CONFIG)
    cfg.model.backbone.pretrained = None
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    ck = load_checkpoint(model, CKPT, map_location='cpu', strict=True)
    model.CLASSES, model.PALETTE = USISDataset.CLASSES, USISDataset.PALETTE
    model.cfg = cfg
    model.eval()
    palette = [tuple(int(c) for c in p) for p in USISDataset.PALETTE]

    coco = COCO(os.path.join(DATA, 'multi_class_annotations/multi_class_test_annotations.json'))
    name2id = {os.path.splitext(im['file_name'])[0]: im['id'] for im in coco.dataset['images']}
    cat2label = {c: USISDataset.CLASSES.index(coco.cats[c]['name']) for c in coco.cats}

    for d in ('input', 'gt', 'ours', 'raw', 'rows'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    rows = []
    for r, name in enumerate(ROWS, 1):
        tag = f'{r}_{name}'
        img = cv2.imread(os.path.join(DATA, 'test', name + '.jpg'))
        cv2.imwrite(os.path.join(OUT, 'input', tag + '.png'), img)
        # ground truth
        anns = coco.loadAnns(coco.getAnnIds(imgIds=name2id[name], iscrowd=False))
        h, w = img.shape[:2]
        boxes = np.array([[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]] for a in anns], np.float32).reshape(-1, 4)
        labels = np.array([cat2label[a['category_id']] for a in anns], np.int64)
        masks = []
        for a in anns:
            seg = a['segmentation']
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w)) if isinstance(seg, list) else (
                mask_utils.frPyObjects(seg, h, w) if isinstance(seg['counts'], list) else seg)
            masks.append(mask_utils.decode(rle).astype(bool))
        gt = imshow_det_bboxes(img.copy(), boxes, labels, np.stack(masks) if masks else None, class_names=model.CLASSES,
                               bbox_color=palette, text_color=palette, mask_color=palette, thickness=2, font_size=13,
                               show=False, out_file=os.path.join(OUT, 'gt', tag + '.png'))
        # prediction
        with torch.no_grad():
            result = inference_detector(model, img)
        model.show_result(img.copy(), result, score_thr=args.thr, bbox_color=palette, text_color=palette,
                          mask_color=palette, thickness=2, font_size=13, show=False,
                          out_file=os.path.join(OUT, 'ours', tag + '.png'))
        ours = cv2.imread(os.path.join(OUT, 'ours', tag + '.png'))  # show_result returns nothing when saving
        gt = cv2.imread(os.path.join(OUT, 'gt', tag + '.png'))
        dets = [dict(cls=model.CLASSES[c], score=round(float(b[4]), 4), box_xyxy=[round(float(v), 1) for v in b[:4]])
                for c, bb in enumerate(result[0]) for b in bb if b[4] >= 0.05]
        dets.sort(key=lambda d: -d['score'])
        json.dump(dict(image=f'USIS10K test/{name}.jpg', model='ViT-UAR-B†', checkpoint=os.path.relpath(CKPT, ROOT),
                       gt=[dict(cls=model.CLASSES[l]) for l in labels], detections=dets),
                  open(os.path.join(OUT, 'raw', tag + '.json'), 'w'), indent=1)
        row = np.hstack([img, gt, ours])
        cv2.imwrite(os.path.join(OUT, 'rows', tag + '.png'), row)
        rows.append(cv2.resize(row, (3 * 400, 300), interpolation=cv2.INTER_AREA))
        shown = [d for d in dets if d["score"] >= args.thr]
        print(f'row {r} {name}: GT {len(anns)} objects ({", ".join(model.CLASSES[l] for l in labels)}); '
              f'ours {len(shown)} >= {args.thr} (' + ', '.join(f"{d['cls']} {d['score']:.2f}" for d in shown) + ')', flush=True)
    cv2.imwrite(os.path.join(OUT, 'grid.png'), np.vstack(rows))
    print('written to', OUT)


if __name__ == '__main__':
    main()
