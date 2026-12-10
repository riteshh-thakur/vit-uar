# ViT-UAR: Vision Transformer for Underwater Adaptable Recognition

ViT-UAR is a backbone for underwater dense prediction: semantic segmentation and instance segmentation / object
detection. It is built on the ViT-UWA adapter ([Jia et al., IEEE TIP 2026](https://github.com/Linqirui/ViT-UWA)) and
changes its attention, its high-resolution convolutional branch and its mask decoder. ViT-UWA's training recipes are
kept unchanged, so every gain comes from the architecture.

One change set covers all sizes (T, S, B, L) and all three benchmarks:
**SUIM** (semantic segmentation, UperNet), **USIS10K** and **UIIS** (instance segmentation, Mask R-CNN).
The same backbone with a light DPT head gives **ViT-Depth** for monocular metric depth on **FLSea-VI** (see [depth/](depth)).

## What ViT-UAR changes

| # | Component | ViT-UWA | ViT-UAR | Extra parameters |
|---|---|---|---|---|
| 1 | Attention in the global blocks (2/5/8/11; L: 5/11/17/23) | full global attention over all N tokens | **SRA 2×2**: queries at full resolution, keys/values from 2×2-pooled tokens; reuses the pretrained `qkv`/`proj` | 0 |
| 2 | Stride-4 projection `fc1` of the Detail-Aware Module | dense HFDConv `C_in → C` | **A2**: trained rank-32 factorisation (3×3 `C_in → 32`, 1×1 `32 → C`) | fewer |
| 3 | Mask head (Mask R-CNN only) | 4-conv FCN, 28×28 masks | **BARIS-style 2-block refinement head**: 14 → 28 → 56 by pixel shuffle, each block fuses RoIAligned P2/P3/P4 crops | + |
| 4 | Export (optional, no retraining) | – | **A1**: the two HFDConv kernels of `fc2`–`fc4` merged into one 3×3 conv (exact); optional MLP pruning with a closed-form refit | fewer |

Two protocol fixes are also applied in the instance-segmentation configs:
- **Padding mask** in the windowed-attention blocks, so that zero-padded tokens receive no attention weight.
- **Matched test normalisation:** ViT-UWA trains with ImageNet mean/std but tests with dataset statistics; ViT-UAR uses ImageNet statistics for both.

The code is in [`vituar/`](vituar):

| File | Contents |
|---|---|
| [`modules.py`](vituar/modules.py) | `SRAttention`, `LowRankConv`, and `apply_vituar`, which converts a ViT-UWA backbone into ViT-UAR |
| [`det/backbone.py`](vituar/det/backbone.py) | `ViTUAR` backbone for MMDetection |
| [`det/heads.py`](vituar/det/heads.py) | `ViTUARRoIHead` and `ViTUARMaskHead` |
| [`seg/backbone.py`](vituar/seg/backbone.py) | `ViTUARSeg` backbone for MMSegmentation |

## Results

All results are single runs. The ViT-UWA numbers are the ones published in the ViT-UWA paper.

### SUIM, semantic segmentation (UperNet, 160k iterations, crop 512)

mIoU (%) with single-scale and multi-scale (+MS) testing:

| Size | Model | #Param | mIoU | +MS |
|---|---|---:|---:|---:|
| T | ViT-UWA-T | 38.2M | 71.41 | 71.60 |
| | **ViT-UAR-T** | **38.05M** | **71.92** | **73.70** |
| S | ViT-UWA-S | 62.1M | 73.45 | 74.35 |
| | **ViT-UAR-S** | **61.69M** | **74.24** | **75.73** |
| B | ViT-UWA-B | 142.7M | 75.25 | 75.39 |
| | **ViT-UAR-B** | **141.88M** | **76.03** | **76.67** |
| L† | ViT-UWA-L† | 375.9M | 76.84 | 77.92 |
| | ViT-UAR-L† | 374.82M | training | training |

Per-class IoU (%) of ViT-UAR, single-scale:

| Model | BW | HD | PF | WR | RO | RI | FV | SR | mIoU | mAcc | aAcc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-UAR-T | 88.09 | 87.08 | 25.51 | 76.39 | 77.53 | 73.82 | 78.38 | 68.55 | 71.92 | 81.04 | 87.64 |
| ViT-UAR-S | 88.85 | 86.53 | 26.69 | 79.68 | 85.66 | 76.55 | 82.13 | 67.81 | 74.24 | 81.64 | 88.54 |
| ViT-UAR-B | 89.24 | 86.50 | 36.35 | 78.93 | 87.11 | 77.59 | 82.75 | 69.82 | 76.03 | 83.76 | 89.24 |

The classes are BW waterbody, HD human divers, PF plants/sea-grass, WR wrecks/ruins, RO robots,
RI reefs/invertebrates, FV fish/vertebrates and SR sea-floor/rocks.

### USIS10K, instance segmentation (Mask R-CNN, 3× schedule), test split

| Size | Model | #Param (trained → after A1) | box AP | mask AP |
|---|---|---:|---:|---:|
| T | ViT-UWA-T | 29.97M | 40.9 | 38.8 |
| | **ViT-UAR-T** | **30.77M → 29.67M** | **42.1** | **41.3** |
| S | ViT-UWA-S | 52.01M | 43.0 | 39.7 |
| | **ViT-UAR-S** | **52.59M → 50.38M** | **43.8** | **42.6** |
| B† | ViT-UWA-B† | 129.28M | 46.4 | 44.2 |
| | **ViT-UAR-B†** | **129.43M → 125.01M** | **47.2** | **46.1** |

† ImageNet-22K pretraining (AugReg).

### FLSea-VI, monocular metric depth (ViT-Depth = ViT-UAR-T + DPT head), full depth range

| Model | #Param | RMSE (m) | RMSE log | SILog | AbsRel |
|---|---:|---:|---:|---:|---:|
| UW-Depth (published, RGB only) | 15.6M | 0.596 | 0.171 | 0.127 | 0.137 |
| **ViT-Depth** | **12.39M** | 0.625 | 0.169 | 0.123 | 0.136 |

Lower is better. ViT-Depth is behind on RMSE and slightly ahead on the other three; see [depth/](depth) for the ranges
below 5 m and 1 m.

### UIIS

Configs for T, S and B† are provided in [`configs/uiis/`](configs/uiis). No UIIS results are reported yet.

## Repository layout

```
vit-uar/
├── vituar/            ViT-UAR modules (the contribution)
├── configs/
│   ├── suim/          UperNet on SUIM: T, S, B, L†   (single-scale and _ms multi-scale test configs)
│   ├── usis10k/       Mask R-CNN on USIS10K: T, S, B†
│   └── uiis/          Mask R-CNN on UIIS: T, S, B†
├── tools/             train / test launchers, export, demo, metrics, SUIM preparation
├── tests/             CPU build checks
├── depth/             ViT-Depth: depth head, FLSea-VI data preparation, training, testing (own README)
├── detection/         ViT-UWA detection code base (MMDetection), used unchanged except as noted below
└── segmentation/      ViT-UWA segmentation code base (MMSegmentation)
```

ViT-UAR registers its modules on top of the ViT-UWA code, which keeps the authors' recipes and evaluation untouched.
Four files of that code are changed:

| File | Change |
|---|---|
| `detection/mmdet_custom/models/backbones/base/vit.py` | padding mask; attention softmax in fp32 |
| `detection/mmdet_custom/models/backbones/vit_uwa.py` | `window_pad_mask` switch; stride-4 output computed in fp32 to avoid fp16 overflow |
| `detection/mmcv_custom/layer_decay_optimizer_constructor.py` | optional `no_decay_embed` (off by default) |
| `segmentation/mmseg_custom/models/backbones/__init__.py` | the unused UniPerceiver/BEiT backbones are imported optionally (they reference a renamed class) |

## Installation

Tested with Python 3.9, PyTorch 1.9.0 + CUDA 11.1 and mmcv-full 1.4.2 on NVIDIA A40 GPUs.

```bash
conda create -n vit-uar python=3.9 -y && conda activate vit-uar
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.2 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install timm==0.4.12 mmdet==2.28.1 numpy==1.24.3 yapf==0.40.1 prettytable pycocotools opencv-python

# compile multi-scale deformable attention (used by both code bases)
cd detection/ops && sh make.sh && cd ../..
```

## Datasets

Put the datasets under `datasets/` in the repository root.

| Dataset | Task | Download |
|---|---|---|
| SUIM | semantic segmentation | official: <https://irvlab.cs.umn.edu/resources/suim-dataset> · Pascal-VOC version used by ViT-UWA: <https://github.com/Linqirui/SUIM-Dataset> |
| UIIS | instance segmentation | <https://github.com/LiamLian0727/WaterMask> |
| USIS10K | instance segmentation | <https://github.com/LiamLian0727/USIS10K> |

**SUIM.** Convert the official release (`train_val/`, `TEST/`) to the Pascal-VOC layout:

```bash
python tools/prepare_suim.py /path/to/SUIM datasets/SUIM
```

This gives 1488 training images and the 110 official test images. 37 training images whose mask size differs from the
image are skipped.

Expected layout:

```
datasets/
├── SUIM/      Images/*.jpg   Label/*.png (class index 0-7)   ImageSets/Segmentation/{train,val,test}.txt
├── UIIS/UDW/  train/  val/   annotations/{train,val}.json
└── USIS10K/   train/  val/  test/   multi_class_annotations/multi_class_{train,val,test}_annotations.json
```

## ImageNet pretrained weights

Training starts from these public weights. Put them in `pretrained/`:

| Weights | Used by | Link |
|---|---|---|
| DeiT-T | T (all datasets) | <https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth> |
| DeiT-S | S (all datasets) | <https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth> |
| DeiT-B | B on SUIM | <https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth> |
| AugReg-B (IN-22K) | B† on USIS10K / UIIS | <https://github.com/czczup/ViT-Adapter/releases/download/v0.3.1/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_384.pth> |
| AugReg-L (IN-22K) | L† on SUIM | <https://github.com/czczup/ViT-Adapter/releases/download/v0.1.6/L_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_384.pth> |

```bash
mkdir -p pretrained && cd pretrained
wget https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth   # and the others you need
cd ..
```

## Training

All commands are run from the repository root. Each recipe uses one GPU with batch size 2, as in ViT-UWA.
Logs and checkpoints are written to `work_dirs/<config name>/`, or to the folder given with `--work-dir`.

**SUIM (semantic segmentation)**

```bash
python tools/train_seg.py configs/suim/vit_uar_upernet_tiny_512_160k_suim.py
python tools/train_seg.py configs/suim/vit_uar_upernet_small_512_160k_suim.py
python tools/train_seg.py configs/suim/vit_uar_upernet_base_512_160k_suim.py
python tools/train_seg.py configs/suim/vit_uar_upernet_large_512_160k_suim.py
```

**USIS10K (instance segmentation)**

```bash
python tools/train_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py
python tools/train_det.py configs/usis10k/vit_uar_small_3x_usis10k.py
python tools/train_det.py configs/usis10k/vit_uar_base_3x_usis10k.py
```

**UIIS (instance segmentation)**

```bash
python tools/train_det.py configs/uiis/vit_uar_tiny_3x_uiis.py
python tools/train_det.py configs/uiis/vit_uar_small_3x_uiis.py
python tools/train_det.py configs/uiis/vit_uar_base_3x_uiis.py
```

Useful options:
- `--seed N` sets the random seed.
- `--resume-from work_dirs/<name>/latest.pth` continues an interrupted run.
- `CUDA_VISIBLE_DEVICES=0` selects the GPU.

Model selection follows ViT-UWA:
- **SUIM:** validation every 1000 iterations (1600 for S); the best checkpoint by mIoU is kept as `best_mIoU_iter_*.pth`.
- **USIS10K and UIIS:** validation every epoch; the best checkpoint by box AP is kept as `best_bbox_mAP_epoch_*.pth`.

## Testing

**SUIM.** The `_ms` config gives the multi-scale (+MS) result:

```bash
# single-scale: per-class IoU / Acc, mIoU, mAcc, aAcc, F-score
python tools/test_seg.py configs/suim/vit_uar_upernet_tiny_512_160k_suim.py    work_dirs/<name>/best_mIoU_iter_XXXX.pth --eval mIoU mFscore
# multi-scale (ratios 0.5-1.75)
python tools/test_seg.py configs/suim/vit_uar_upernet_tiny_512_160k_suim_ms.py work_dirs/<name>/best_mIoU_iter_XXXX.pth --eval mIoU mFscore
```

**USIS10K / UIIS**

```bash
# box and mask AP (AP, AP50, AP75, APs, APm, APl)
python tools/test_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py work_dirs/<name>/best_bbox_mAP_epoch_XX.pth --eval bbox segm

# all metrics: AP/AR by size, AP at IoU 0.9, per-class AP
python tools/test_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py work_dirs/<name>/best_bbox_mAP_epoch_XX.pth --out results.pkl
python tools/full_metrics_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py results.pkl metrics.json
```

## Export (A1 merge and optional MLP pruning)

```bash
# A1 only (exact): writes export_a1.pth + export_a1.py and evaluates the reloaded model on val and test
python tools/export_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py work_dirs/<name>/best_bbox_mAP_epoch_XX.pth work_dirs/<name>/export
# A1 + 30 % MLP pruning with closed-form refit (128 training images for calibration)
python tools/export_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py work_dirs/<name>/best_bbox_mAP_epoch_XX.pth work_dirs/<name>/export --prune 0.30
```

The exported checkpoint is used with the exported config (`export_a1*.py`) by `test_det.py` and `demo_det.py`.

## Demo

```bash
python tools/demo_det.py --config configs/usis10k/vit_uar_tiny_3x_usis10k.py --checkpoint path/to/checkpoint.pth \
       --input path/to/image_or_folder --out-dir demo_out --thr 0.5
```

For each image, the demo writes `<name>_result.png` (masks, boxes and labels) and `<name>_result.json`.

## Build check (CPU)

```bash
python tests/check_build.py
```

This builds every config, checks parameter counts and the SRA block placement, and verifies that the A1 merge is exact
and that exported checkpoints reload. It needs neither a GPU nor a dataset.

## Acknowledgements and licence

This repository builds on [ViT-UWA](https://github.com/Linqirui/ViT-UWA), [ViT-Adapter](https://github.com/czczup/ViT-Adapter),
[MMDetection](https://github.com/open-mmlab/mmdetection) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation).
The BARIS-style mask head implements the refinement decoder described in [arXiv:2504.19643](https://arxiv.org/abs/2504.19643).
SRA follows the spatial-reduction attention of PVT. The code is released under the Apache License 2.0 ([LICENSE.md](LICENSE.md)),
like the code bases it builds on.
