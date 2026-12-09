"""BARIS-style mask decoder (our implementation of Eq. 1-7 of arXiv 2504.19643; no official code was available) as the mask head of the ViT-UAR Mask R-CNN: the 14x14 RoI feature is refined by n_blocks blocks (14 -> 28 -> 56 by pixel shuffle), each fusing RoIAligned P2/P3/P4 crops.
Deviations from the paper's text (it leaves them open): RoIAlign is applied to the FPN stages P2/P3/P4 (strides 4/8/16) at the box and resolution of each refine block, and the
depth-wise-separable convs run on those crops (cheaper than on whole feature maps); LN = GroupNorm(1, C); the coarse RoI feature (14x14, from the stock extractor) plays F4.
ViT-UAR mask head. An empty-RoI guard lets batches without positive proposals pass."""
import torch, torch.nn as nn, torch.nn.functional as F
from mmcv.ops import RoIAlign
from mmdet.models.builder import HEADS
from mmdet.models.roi_heads import StandardRoIHead
from mmdet.models.roi_heads.mask_heads import FCNMaskHead

class DSConv(nn.Module):
    def __init__(self, C):
        super().__init__(); self.dw = nn.Conv2d(C, C, 3, padding=1, groups=C); self.pw = nn.Conv2d(C, C, 1); self.act = nn.GELU()
    def forward(self, x): return self.act(self.pw(self.dw(x)))

class RefineBlock(nn.Module):
    def __init__(self, C, res, strides=(4, 8, 16)):
        super().__init__(); self.res = res
        self.ras = nn.ModuleList([RoIAlign((res, res), 1.0 / s, 0, 'avg', True) for s in strides])
        self.ds_f = nn.ModuleList([DSConv(C) for _ in strides]); self.ds_4 = DSConv(C)
        self.fuse = nn.Conv2d(4 * C, C, 1); self.conv3 = nn.Conv2d(C, C, 3, padding=1); self.ln_y = nn.GroupNorm(1, C)
        self.v = nn.Conv2d(C, C, 1); self.w = DSConv(C); self.ln_z = nn.GroupNorm(1, C)
        self.mlp = nn.Sequential(nn.Conv2d(C, 2 * C, 1), nn.GELU(), nn.Conv2d(2 * C, C, 1))
        self.dw = nn.ModuleList([nn.Conv2d(C, C, k, padding=k // 2, groups=C) for k in (3, 5, 7)])
        self.up = nn.Conv2d(C, 4 * C, 1); self.ps = nn.PixelShuffle(2)
    def forward(self, f, rois, feats):
        if rois.shape[0] == 0:   # no positive proposals in the batch: RoIAlign cannot run on 0 RoIs (CUDA 'invalid configuration argument'); the stock head skips this case too
            return f.new_zeros(0, f.shape[1], 2 * f.shape[2], 2 * f.shape[3])
        xs = [d(ra(feats[n].float(), rois.float()).to(f.dtype)) for n, (ra, d) in enumerate(zip(self.ras, self.ds_f))]   # X'_1..3
        x4 = self.ds_4(f); xh = self.fuse(torch.cat([x4] + xs, 1))                                                          # MSGRN
        y = self.ln_y(self.conv3(xh)); z = torch.sigmoid(self.w(xs[0])) * (y * self.v(xh))                                  # MSGAttention
        z = self.mlp(self.ln_z(z)) + z; fh = z + x4
        u = sum(dw(fh) for dw in self.dw) / 3.0                                                                              # DSU
        return self.ps(self.up(u))

@HEADS.register_module()
class ViTUARMaskHead(FCNMaskHead):
    def __init__(self, n_blocks=3, **kw):
        super().__init__(num_convs=0, upsample_cfg=dict(type=None), conv_out_channels=256, **kw)
        self.blocks = nn.ModuleList([RefineBlock(256, 14 * 2 ** i) for i in range(n_blocks)])
    def forward(self, x, rois=None, feats=None):
        for b in self.blocks: x = b(x, rois, feats)
        return self.conv_logits(x)

@HEADS.register_module()
class ViTUARRoIHead(StandardRoIHead):
    def _mask_forward(self, x, rois=None, pos_inds=None, bbox_feats=None):
        assert rois is not None
        mask_feats = self.mask_roi_extractor(x[:self.mask_roi_extractor.num_inputs], rois)
        return dict(mask_pred=self.mask_head(mask_feats, rois, x), mask_feats=mask_feats)
