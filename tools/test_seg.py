"""Test ViT-UAR (UperNet on SUIM). Same command-line options as the authors' segmentation/test.py.
Example: python tools/test_seg.py configs/suim/vit_uar_upernet_tiny_512_160k_suim.py path/to/checkpoint.pth --eval mIoU mFscore"""
from _launch import launch

if __name__ == "__main__":
    launch("seg", "test.py")
