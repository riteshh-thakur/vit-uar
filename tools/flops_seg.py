"""Parameters and FLOPs (GMACs) of the SUIM models at 512 x 512, for ViT-UWA and ViT-UAR counted the same way.

"paper" column  = the authors' segmentation/get_flops.py convention: mmcv's hook counter on forward_dummy plus the
                  attention matrix products (2*N*N*C per global block). For SRA blocks the products are 2*N*N'*C
                  (N' = N/4 keys) and the q / kv projections, which SRA computes functionally and the hooks therefore
                  miss, are added.
"complete"      = paper + the functional 3x3 conv of the authors' HFDConv (DAM fc1-fc4), which no hook sees.
1 multiply-accumulate is counted as 1 FLOP (mmcv convention, as in the paper). Runs on the CPU.

Usage: CUDA_VISIBLE_DEVICES= python tools/flops_seg.py [tiny small base large]
"""
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = os.path.join(ROOT, 'segmentation')
sys.path[:0] = [SEG, ROOT]
os.chdir(SEG)
import ops.modules.ms_deform_attn as MD  # noqa: E402
from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch  # noqa: E402


class _CPUDeformAttn:
    @staticmethod
    def apply(v, s, l, loc, w, step):
        return ms_deform_attn_core_pytorch(v, s, loc, w)


MD.MSDeformAttnFunction = _CPUDeformAttn
from mmcv import Config  # noqa: E402
from mmcv.cnn import get_model_complexity_info  # noqa: E402
from mmcv.cnn.utils import revert_sync_batchnorm  # noqa: E402
from mmseg.models import build_segmentor  # noqa: E402
import mmseg_custom  # noqa: E402,F401
import vituar.seg  # noqa: E402,F401

H = W = 512
AUTHORS = {'tiny': 'upernet_deit_uwa_tiny', 'small': 'upernet_deit_uwa_small', 'base': 'upernet_deit_uwa_base',
           'large': 'upernet_augreg_uwa_large'}


def measure(path):
    cfg = Config.fromfile(path)
    cfg.model.pretrained = None
    m = revert_sync_batchnorm(build_segmentor(cfg.model)).eval()  # SyncBN cannot run on the CPU
    params = sum(p.numel() for p in m.parameters())
    m.forward = m.forward_dummy
    hooks, _ = get_model_complexity_info(m, (3, H, W), as_strings=False, print_per_layer_stat=False)
    bb = m.backbone
    C, N = bb.embed_dim, (H // 16) * (W // 16)
    attn = 0.0
    for blk in bb.blocks:
        if type(blk.attn).__name__ == 'SRAttention':
            n2 = math.ceil(H / 16 / blk.attn.r) * math.ceil(W / 16 / blk.attn.r)
            attn += 2 * N * n2 * C + N * C * C + n2 * 2 * C * C
        else:
            attn += 2 * N * N * C
    hfd = 0.0
    for i, s in zip((1, 2, 3, 4), (4, 8, 16, 32)):
        f = getattr(bb.dam, f'fc{i}')
        if hasattr(f, 'conv1_2'):
            hfd += f.conv1_2.in_channels * C * 9 * (H // s) * (W // s)
    return params / 1e6, (hooks + attn) / 1e9, (hooks + attn + hfd) / 1e9


if __name__ == '__main__':
    torch.set_num_threads(8)
    for v in (sys.argv[1:] or ['tiny', 'small', 'base']):
        for name, path in (('ViT-UWA', os.path.join(SEG, 'configs/SUIM', f'{AUTHORS[v]}_512_160k_SUIM.py')),
                           ('ViT-UAR', os.path.join(ROOT, 'configs/suim', f'vit_uar_upernet_{v}_512_160k_suim.py'))):
            p, paper, full = measure(path)
            print(f'RESULT {v:6s} {name}: params {p:.2f}M  GMACs paper-method {paper:.1f}  complete {full:.1f}', flush=True)
