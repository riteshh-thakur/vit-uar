# ViT-UAR-S, UIIS, Mask R-CNN. Training recipe = the ViT-UWA authors' small 3x recipe for UIIS, unchanged
# (detection/configs/mask_rcnn/mask_rcnn_deit_uwa_small_fpn_3x_UIIS.py): DeiT-S (ImageNet-1K) init, 36 epochs, AdamW lr 1e-4 wd 0.05, step decay x0.1 at epochs 27 and 33,
# 500-iter linear warm-up, batch 2 on 1 GPU, fp16, multi-scale training as in the authors' config.
# ViT-UAR changes: SRA 2x2 in the global blocks 2/5/8/11, A2 rank-32 fc1, BARIS-style 2-block 56x56 mask head.
# Protocol fixes: padding mask in the windowed blocks; test normalisation matched to training (ImageNet mean/std; the
# authors' dataset config normalises test images with dataset statistics while training uses ImageNet statistics).
# UIIS has no separate test split: val and test both use the UIIS val set (as in the authors' config).
# Model selection: validation every epoch, best checkpoint by val bbox mAP, last 3 checkpoints kept.
_base_ = ['../../detection/configs/mask_rcnn/mask_rcnn_deit_uwa_small_fpn_3x_UIIS.py']
model = dict(
    backbone=dict(type='ViTUAR', sra_blocks=[2, 5, 8, 11], sra_ratio=2, fc1_rank=32,
                  window_pad_mask=True,
                  pretrained='../pretrained/deit_small_patch16_224-cd65a155.pth'),
    roi_head=dict(
        type='ViTUARRoIHead',
        mask_head=dict(_delete_=True, type='ViTUARMaskHead', n_blocks=2, num_classes=7,
                       loss_mask=dict(type='CrossEntropyLoss', use_mask=True, loss_weight=1.0))),
    train_cfg=dict(rcnn=dict(mask_size=56)))
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(1333, 800), flip=False,
         transforms=[dict(type='Resize', keep_ratio=True), dict(type='RandomFlip'), dict(type='Normalize', **img_norm_cfg),
                     dict(type='Pad', size_divisor=32), dict(type='ImageToTensor', keys=['img']), dict(type='Collect', keys=['img'])])]
# The authors' UIIS dataset config uses CocoDataset (80 COCO class names); their UIISDataset holds the 7 UIIS classes.
data = dict(train=dict(type='UIISDataset'), val=dict(type='UIISDataset', pipeline=test_pipeline),
            test=dict(type='UIISDataset', pipeline=test_pipeline))
evaluation = dict(interval=1, metric=['bbox', 'segm'], save_best='auto')
checkpoint_config = dict(interval=1, max_keep_ckpts=3, save_last=True)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
