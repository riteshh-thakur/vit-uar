"""Test ViT-UAR (Mask R-CNN on USIS10K / UIIS). Same command-line options as the authors' detection/test.py.
Example: python tools/test_det.py configs/usis10k/vit_uar_tiny_3x_usis10k.py path/to/checkpoint.pth --eval bbox segm"""
from _launch import launch

if __name__ == "__main__":
    launch("det", "test.py")
