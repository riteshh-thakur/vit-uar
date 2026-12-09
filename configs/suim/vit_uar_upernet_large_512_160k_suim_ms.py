# ViT-UAR-L† + UperNet on SUIM, MULTI-SCALE test (Table I +MS column).
# Recipe = the ViT-UWA authors' SUIM config, unchanged (segmentation/configs/SUIM_ms/upernet_augreg_uwa_large_512_160k_SUIM_ms.py).
# ViT-UAR changes: SRA 2x2 in blocks 5/11/17/23, A2 rank-32 fc1. SRA blocks for L = the global-attention blocks of the authors' ViT-UWA-L
#  detection model (last block of each interaction stage); the same rule gives 2/5/8/11 for T/S/B.
# Dataset: SUIM in Pascal-VOC layout (datasets/SUIM); validation = the 110-image TEST split, as in the authors' config
#  (the best checkpoint is selected by mIoU on that split).
_base_ = ['../../segmentation/configs/SUIM_ms/upernet_augreg_uwa_large_512_160k_SUIM_ms.py']
model = dict(backbone=dict(type='ViTUARSeg', sra_blocks=[5, 11, 17, 23], sra_ratio=2, fc1_rank=32))
data_root = '../datasets/SUIM'
_ds = dict(type='SUIMDataset', data_root=data_root, img_dir='Images', ann_dir='Label')
data = dict(train=dict(_ds, split='ImageSets/Segmentation/train.txt'),
            val=dict(_ds, split='ImageSets/Segmentation/test.txt'),
            test=dict(_ds, split='ImageSets/Segmentation/test.txt'))
