"""ViT-Depth: monocular metric depth estimation with the ViT-UAR backbone and a light DPT-style head.

The backbone is ViT-UAR exactly as used for detection and segmentation (ViT-UWA adapter + SRA 2x2 in the global
blocks + A2 low-rank fc1); only the head changes. Importing this package puts the ViT-UAR code base on the path.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # vit-uar/
DET = os.path.join(ROOT, 'detection')
for p in (DET, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from .model import ViTDepth, build_model  # noqa: E402,F401
