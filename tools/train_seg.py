"""Train ViT-UAR (UperNet on SUIM). Same command-line options as the authors' segmentation/train.py.
Example: python tools/train_seg.py configs/suim/vit_uar_upernet_tiny_512_160k_suim.py"""
from _launch import launch

if __name__ == "__main__":
    launch("seg", "train.py")
