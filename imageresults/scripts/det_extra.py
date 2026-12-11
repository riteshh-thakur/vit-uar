"""Extra USIS10K test images for the paper: ground truth, USIS-SAM, ViT-UWA-B† and ViT-UAR-B† drawn by one renderer.

Images are chosen by a rule fixed before looking at any result: the test images sorted by name, at positions N/4, N/2 and
3N/4 (test_00400, test_00799, test_01198). ViT-UWA-B† is our own training run (its saved test predictions); USIS-SAM uses
the authors' released weights (usis_sam_predict.py). All detections with score >= 0.3 are drawn.
    CUDA_VISIBLE_DEVICES= ../.env/bin/python imageresults/scripts/det_extra.py USIS_SAM.pkl [names...]
"""
import os
import pickle
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_usis10k as D  # noqa: E402

THR = 0.3


def main():
    usam = pickle.load(open(sys.argv[1], 'rb'))
    sys.path[:0] = [D.DET, ROOT]
    os.chdir(D.DET)
    from pycocotools.coco import COCO
    coco = COCO(os.path.join(D.DATA, 'multi_class_annotations/multi_class_test_annotations.json'))
    files = sorted(im['file_name'] for im in coco.dataset['images'])
    N = len(files)
    rule = [os.path.splitext(files[k * N // 4])[0] for k in (1, 2, 3)]
    names = sys.argv[2:] or rule
    out = os.path.join(ROOT, 'imageresults', 'detection_usis10k', 'extra')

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
    import mmdet_custom  # noqa: F401
    import vituar.det  # noqa: F401
    torch.set_num_threads(8)
    cfg = Config.fromfile(D.CONFIG)
    cfg.model.backbone.pretrained = None
    cfg.model.train_cfg = None
    net = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(net, D.CKPT, map_location='cpu', strict=True)
    net.cfg = cfg
    net.eval()
    pal = [tuple(int(c) for c in p) for p in USISDataset.PALETTE]
    cls = USISDataset.CLASSES
    cat2label = {c: cls.index(coco.cats[c]['name']) for c in coco.cats}
    uwa = pickle.load(open(os.path.join(ROOT, 'outputs/baselines/vit_uwa_base_augreg_usis10k/test_results.pkl'), 'rb'))
    order = {os.path.splitext(im['file_name'])[0]: i for i, im in enumerate(coco.dataset['images'])}
    name2id = {os.path.splitext(im['file_name'])[0]: im['id'] for im in coco.dataset['images']}
    us_classes = ['wrecks/ruins', 'fish', 'reefs', 'aquatic plants', 'human divers', 'robots', 'sea-floor']  # their config

    def draw(tag, img, boxes, scores, labels, masks):
        keep = np.arange(len(labels)) if scores is None else np.where(scores >= THR)[0]
        b = np.asarray(boxes, np.float32).reshape(-1, 4)[keep]
        if scores is not None:
            b = np.hstack([b, scores[keep, None]])
        m = np.stack([masks[i] for i in keep]) if len(keep) else None
        p = os.path.join(out, tag)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if len(keep):
            imshow_det_bboxes(img.copy(), b, labels[keep], m, class_names=cls, bbox_color=pal, text_color=pal, mask_color=pal,
                              thickness=2, font_size=13, show=False, out_file=p)
        else:
            cv2.imwrite(p, img)
        return [f'{cls[l]}' + ('' if scores is None else f' {scores[i]:.2f}') for i, l in zip(keep, labels[keep])]

    def unpack(res):
        bb = np.concatenate(res[0], 0)
        lab = np.concatenate([np.full(len(x), c, int) for c, x in enumerate(res[0])])
        ms = [(mask_utils.decode(m).astype(bool) if isinstance(m, dict) else np.asarray(m, bool)) for s in res[1] for m in s]
        o = np.argsort(-bb[:, 4]) if len(bb) else np.arange(0)
        return bb[o, :4], bb[o, 4], lab[o], [ms[i] for i in o]

    for nm in names:
        img = cv2.imread(os.path.join(D.DATA, 'test', nm + '.jpg'))
        h, w = img.shape[:2]
        os.makedirs(os.path.join(out, 'input'), exist_ok=True)
        cv2.imwrite(os.path.join(out, 'input', nm + '.png'), img)
        anns = coco.loadAnns(coco.getAnnIds(imgIds=name2id[nm], iscrowd=False))
        gb = [[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]] for a in anns]
        g = draw(f'gt/{nm}.png', img, gb, None, np.array([cat2label[a['category_id']] for a in anns]),
                 [coco.annToMask(a).astype(bool) for a in anns])
        u = usam[nm]
        lab = np.array([cls.index(us_classes[l]) for l in u['labels']], int)
        s = draw(f'usis_sam/{nm}.png', img, u['bboxes'], u['scores'], lab, [mask_utils.decode(m).astype(bool) for m in u['masks']])
        v = draw(f'vit_uwa/{nm}.png', img, *unpack(uwa[order[nm]]))
        with torch.no_grad():
            r = inference_detector(net, img)
        o = draw(f'ours/{nm}.png', img, *unpack(r))
        print(f'{nm} {(h, w)}\n  GT       {g}\n  USIS-SAM {s}\n  ViT-UWA  {v}\n  ours     {o}', flush=True)


if __name__ == '__main__':
    main()
