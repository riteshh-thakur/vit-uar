"""ViT-UAR backbone for instance segmentation / detection (MMDetection).

The ViT-UWA backbone (HFCP, DAM, VDCF interaction and ViT blocks unchanged) with SRA 2x2 in the global-attention
blocks and the A2 low-rank fc1; see vituar/modules.py. The windowed blocks use the padding mask (window_pad_mask=True in
the configs) so that zero-padded tokens take no attention weight.
"""
from mmdet.models.builder import BACKBONES
from mmdet_custom.models.backbones.vit_uwa import ViTUWA

from ..modules import apply_vituar


@BACKBONES.register_module()
class ViTUAR(ViTUWA):
    def __init__(self, sra_blocks=(2, 5, 8, 11), sra_ratio=2, fc1_rank=32, hfd_merged=False, mlp_hidden=None,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sra_blocks, self.sra_ratio, self.fc1_rank = tuple(sra_blocks), sra_ratio, fc1_rank
        apply_vituar(self, self.sra_blocks, sra_ratio, fc1_rank, hfd_merged, mlp_hidden)
