"""Train ViT-UAR (Mask R-CNN on USIS10K / UIIS). Same command-line options as the authors' detection/train.py.
Example: python tools/train_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py"""
from _launch import launch

if __name__ == "__main__":
    launch("det", "train.py")
