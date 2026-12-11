"""USIS-SAM (Lian et al., ICML 2024) on USIS10K test images, with the authors' released multi-class weights. CPU only.

Runs in its own environment (torch 2.1 + mmdet 3.3), reads github.com/LiamLian0727/USIS10K as a library and writes
predictions only; drawing is done by det_extra.py with the same renderer as the other models.
    <usis-sam-env>/bin/python imageresults/scripts/usis_sam_predict.py OUT.pkl test_00400 ...
"""
import os
import pickle
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
CM = os.path.join(ROOT, 'comparison_models')
DATA = os.path.join(os.path.dirname(ROOT), 'data', 'USIS10K', 'test')


def main():
    out, names = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(int(os.environ.get('THREADS', 8)))
    sys.path.append(os.path.join(CM, 'usis_sam'))  # last, so nothing in it can shadow an installed module
    from mmdet.utils import register_all_modules
    register_all_modules()
    import project.our.our_model  # noqa: F401
    from mmengine.config import Config
    from mmdet.registry import MODELS
    from mmdet.structures import DetDataSample
    from mmcv.transforms import Compose  # noqa: F401
    from pycocotools import mask as mask_utils

    cfg = Config.fromfile(os.path.join(CM, 'usis_sam/project/our/configs/multiclass_usis_train.py'), import_custom_modules=False)
    sam = os.path.join(CM, 'weights/sam-vit-huge-config')  # architecture only: the released checkpoint holds all weights
    m = cfg.model
    m.shared_image_embedding.hf_pretrain_name = sam
    m.backbone.hf_pretrain_name = sam
    m.roi_head.mask_head.mask_decoder.hf_pretrain_name = sam
    for part in (m.shared_image_embedding, m.backbone, m.roi_head.mask_head.mask_decoder):
        part.init_cfg = None
    net = MODELS.build(m)
    sd = torch.load(os.path.join(CM, 'weights/usis_sam/usis_sam_multiclass.pth'), map_location='cpu', weights_only=True)
    sd = sd.get('state_dict', sd)
    info = net.load_state_dict(sd, strict=False)
    print('missing', info.missing_keys[:8], len(info.missing_keys), '| unexpected', info.unexpected_keys[:8], len(info.unexpected_keys))
    print(f'parameters {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M', flush=True)
    net.eval()
    res = {}
    for nm in names:
        img = cv2.imread(os.path.join(DATA, nm + '.jpg'))
        h, w = img.shape[:2]
        s = min(1024 / h, 1024 / w)  # test pipeline: Resize(1024, keep ratio) then Pad to 1024 x 1024
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        pad = np.empty((1024, 1024, 3), np.float32)
        pad[:] = (0.406 * 255, 0.456 * 255, 0.485 * 255)
        pad[:nh, :nw] = cv2.resize(img.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
        ds = DetDataSample(metainfo=dict(img_id=0, img_path=nm, ori_shape=(h, w), img_shape=(nh, nw), pad_shape=(1024, 1024),
                                         scale_factor=(nw / w, nh / h)))
        data = net.data_preprocessor(dict(inputs=[torch.from_numpy(pad.transpose(2, 0, 1).copy())], data_samples=[ds]), False)
        with torch.no_grad():
            p = net.predict(data['inputs'], data['data_samples'], rescale=True)[0].pred_instances
        masks = p.masks.cpu().numpy().astype(np.uint8)
        res[nm] = dict(bboxes=p.bboxes.numpy(), scores=p.scores.numpy(), labels=p.labels.numpy(),
                       masks=[mask_utils.encode(np.asfortranarray(x)) for x in masks], shape=(h, w))
        keep = p.scores >= 0.3
        print(nm, (h, w), masks.shape, [(int(l), round(float(c), 2)) for l, c in zip(p.labels[keep], p.scores[keep])], flush=True)
    with open(out, 'wb') as f:
        pickle.dump(res, f)


if __name__ == '__main__':
    main()
