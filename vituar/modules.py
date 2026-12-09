"""Framework-independent ViT-UAR building blocks (plain PyTorch)."""
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast


class SRAttention(nn.Module):
    """Spatial-reduction attention for a global-attention ViT block.

    Queries stay at full token resolution; keys and values are computed from the token grid average-pooled r x r.
    The block's pretrained qkv and proj layers are reused as they are (pooling then a linear map equals the linear map
    then pooling), so the module adds no parameters and starts from the pretrained attention.
    """

    def __init__(self, orig, r):
        super().__init__()
        self.qkv, self.proj, self.num_heads, self.scale, self.r = orig.qkv, orig.proj, orig.num_heads, orig.scale, r

    def forward(self, x, H, W):
        B, N, C = x.shape
        h = self.num_heads
        hd = C // h
        wt, b = self.qkv.weight, self.qkv.bias
        q = F.linear(x, wt[:C], None if b is None else b[:C]).view(B, N, h, hd).transpose(1, 2)
        xp = F.avg_pool2d(x.transpose(1, 2).reshape(B, C, H, W), self.r, self.r, ceil_mode=True,
                          count_include_pad=False).flatten(2).transpose(1, 2)
        kv = F.linear(xp, wt[C:], None if b is None else b[C:]).view(B, -1, 2, h, hd).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        with autocast(enabled=False):  # q.k^T and softmax in fp32 (fp16 can overflow)
            a = ((q.float() @ k.float().transpose(-2, -1)) * self.scale).softmax(-1)
        return self.proj((a.to(v.dtype) @ v).transpose(1, 2).reshape(B, N, C))


class LowRankConv(nn.Module):
    """A2: a C_in -> C_out 3x3 conv factorised as 3x3 C_in -> rank followed by 1x1 rank -> C_out."""

    def __init__(self, cin, cout, rank):
        super().__init__()
        self.reduce = nn.Conv2d(cin, rank, 3, padding=1, bias=False)
        self.expand = nn.Conv2d(rank, cout, 1, bias=True)

    def forward(self, x):
        return self.expand(self.reduce(x))


def apply_vituar(backbone, sra_blocks, sra_ratio, fc1_rank, hfd_merged=False, mlp_hidden=None):
    """Turn a ViT-UWA backbone (detection or segmentation version) into ViT-UAR in place.

    sra_blocks : indices of the global-attention blocks that get SRA (T/S/B: 2, 5, 8, 11; L: 5, 11, 17, 23).
    fc1_rank   : rank of the A2 factorisation of the DAM's stride-4 projection fc1 (0 keeps the original fc1).
    hfd_merged : load-time switch for exported checkpoints: fc2-fc4 are single 3x3 convs (A1).
    mlp_hidden : load-time switch for exported checkpoints with pruned MLPs: hidden width of each block.
    """
    for i in sra_blocks:
        backbone.blocks[i].attn = SRAttention(backbone.blocks[i].attn, sra_ratio)
    if fc1_rank:
        cin = backbone.dam.fc1.conv1_2.in_channels
        backbone.dam.fc1 = LowRankConv(cin, backbone.embed_dim, fc1_rank)
        backbone.dam.fc1.apply(backbone._init_weights)
    if hfd_merged:
        for name in ('fc2', 'fc3', 'fc4'):
            h = getattr(backbone.dam, name)
            setattr(backbone.dam, name, nn.Conv2d(h.conv1_2.in_channels, h.conv1_2.out_channels, 3, padding=1, bias=True))
    if mlp_hidden is not None:
        assert len(mlp_hidden) == len(backbone.blocks)
        for blk, hid in zip(backbone.blocks, mlp_hidden):
            if hid != blk.mlp.fc1.out_features:
                blk.mlp.fc1 = nn.Linear(backbone.embed_dim, hid)
                blk.mlp.fc2 = nn.Linear(hid, backbone.embed_dim)
