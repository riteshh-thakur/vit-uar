"""ViT-UAR: Vision Transformer for Underwater Adaptable Recognition.

ViT-UAR builds on the ViT-UWA adapter (Jia et al., IEEE TIP 2026) and changes it in three trained places plus one
export-time step:
  * SRA 2x2 in the global-attention blocks (queries at full resolution, keys/values from 2x2-pooled tokens; reuses the
    pretrained qkv/proj, so it adds no parameters);
  * A2: the stride-4 projection fc1 of the Detail-Aware Module as a trained rank-32 factorisation;
  * (instance segmentation only) a BARIS-style 2-block refinement mask head that predicts 56x56 masks;
  * A1 at export: the two HFDConv kernels of fc2-fc4 merged into one 3x3 conv (exact).

Sub-packages: ``vituar.det`` (MMDetection: Mask R-CNN on USIS10K / UIIS) and ``vituar.seg`` (MMSegmentation: UperNet on
SUIM). ``vituar.modules`` holds the framework-independent building blocks.
"""
