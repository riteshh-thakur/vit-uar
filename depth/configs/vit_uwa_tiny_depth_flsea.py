# Same-head baseline: the original ViT-UWA-T backbone (no SRA, full-rank fc1) with the identical head and recipe.
# Used only to show how much of the result comes from the ViT-UAR backbone.
_base_ = ['vit_depth_tiny_flsea.py']
model = dict(backbone=dict(sra_blocks=[], fc1_rank=0))
