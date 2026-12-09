"""ViT-UAR backbone for semantic segmentation (MMSegmentation, UperNet).

The same changes as the detection backbone, applied to the ViT-UWA segmentation backbone (all blocks use global
attention there): SRA 2x2 in blocks 2/5/8/11 (T/S/B) or 5/11/17/23 (L), and the A2 low-rank fc1. The BARIS mask head
belongs to Mask R-CNN and has no counterpart in UperNet.
"""
from mmseg.models.builder import BACKBONES
from mmseg_custom.models.backbones.vit_uwa import ViTUWA

from ..modules import apply_vituar


@BACKBONES.register_module()
class ViTUARSeg(ViTUWA):
    def __init__(self, sra_blocks=(2, 5, 8, 11), sra_ratio=2, fc1_rank=32, hfd_merged=False, mlp_hidden=None,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sra_blocks, self.sra_ratio, self.fc1_rank = tuple(sra_blocks), sra_ratio, fc1_rank
        apply_vituar(self, self.sra_blocks, sra_ratio, fc1_rank, hfd_merged, mlp_hidden)
