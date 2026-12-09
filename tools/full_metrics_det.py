"""All metrics of saved test detections (no model inference): COCO AP/AR (box and mask), AP at IoU 0.5/0.75/0.9, AP by size,
AR by size and per-class AP.
Usage: python tools/test_det.py CONFIG CKPT --out results.pkl  then  python tools/full_metrics_det.py CONFIG results.pkl metrics.json"""
import json, sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(ROOT, 'detection'), ROOT]
import mmcv, mmcv_custom, mmdet_custom, vituar.det  # noqa
import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataset
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
cfg_p, res_p, out_p = (os.path.abspath(x) for x in sys.argv[1:4]); os.chdir(os.path.join(ROOT, 'detection'))
cfg = Config.fromfile(cfg_p); cfg.data.test.test_mode = True
ds = build_dataset(cfg.data.test); res = mmcv.load(res_p)
out = {}
for typ in ('bbox', 'segm'):
    d = ds.evaluate(res, metric=[typ], classwise=True, metric_items=['mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l', 'AR@100', 'AR@300', 'AR@1000', 'AR_s@1000', 'AR_m@1000', 'AR_l@1000'])
    d90 = ds.evaluate(res, metric=[typ], iou_thrs=[0.9])
    out[typ] = {k: float(v) for k, v in d.items() if 'copypaste' not in k and not k.startswith(typ + '_mAP_copy')}
    out[typ]['AP90'] = float(d90[f'{typ}_mAP'])
json.dump(out, open(out_p, 'w'), indent=1)
print(json.dumps(out, indent=1))
