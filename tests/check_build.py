"""CPU checks for ViT-UAR (no GPU and no dataset needed; MSDeformAttn runs through its PyTorch fallback).
  1. every detection config (USIS10K, UIIS) and segmentation config (SUIM) builds, with SRA in the intended blocks;
  2. parameter counts match the trained models;
  3. A1 (HFDConv merge) is exact, and an exported (A1 + pruned-MLP) config reloads strictly and reproduces the model.
Usage: python tests/check_build.py"""
import copy, glob, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ok = True


def chk(name, cond, msg=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, msg, flush=True)


def det_checks():
    import torch, torch.nn as nn
    DET = os.path.join(ROOT, 'detection')
    sys.path[:0] = [DET, ROOT, os.path.join(ROOT, 'tools')]
    os.chdir(DET)
    import ops.modules.ms_deform_attn as MD
    from ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch

    class _F:
        @staticmethod
        def apply(v, s, l, loc, w, step):
            return ms_deform_attn_core_pytorch(v, s, loc, w)
    MD.MSDeformAttnFunction = _F
    from mmcv import Config
    from mmcv.runner import load_state_dict
    from mmdet.models import build_detector
    import mmdet_custom, vituar.det  # noqa: F401
    from export_det import merge_a1
    expect = {'tiny': 30.773, 'small': 52.590, 'base': 129.434}
    for cfg_path in sorted(glob.glob(os.path.join(ROOT, 'configs/usis10k/*.py')) + glob.glob(os.path.join(ROOT, 'configs/uiis/*.py'))):
        cfg = Config.fromfile(cfg_path); cfg.model.backbone.pretrained = None
        m = build_detector(cfg.model)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        size = os.path.basename(cfg_path).split('_')[2]
        sra = [i for i, b in enumerate(m.backbone.blocks) if type(b.attn).__name__ == 'SRAttention']
        chk(f'build {os.path.relpath(cfg_path, ROOT)}', sra == [2, 5, 8, 11] and type(m.roi_head.mask_head).__name__ == 'ViTUARMaskHead'
            and abs(n - expect[size]) < 0.002, f'{n:.3f}M (expected {expect[size]}M), SRA {sra}, dataset {cfg.data.test.type}')
    torch.manual_seed(0)
    cfg = Config.fromfile(os.path.join(ROOT, 'configs/usis10k/vit_uar_tiny_3x_usis10k.py')); cfg.model.backbone.pretrained = None
    m = build_detector(cfg.model).eval()
    chk('padding mask in the windowed blocks', all(m.backbone.blocks[i].attn.pad_mask for i in (0, 1, 3, 4, 6, 7, 9, 10)))
    x = torch.randn(1, 3, 320, 416)
    with torch.no_grad():
        o_ref = m.backbone(x); merge_a1(m); o_a1 = m.backbone(x)
    d = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(o_a1, o_ref))
    chk('A1 merge exact', d < 1e-5, f'max rel diff {d:.2e}')
    n1 = sum(p.numel() for p in m.parameters()) / 1e6
    chk('T params after A1 = 29.667M', abs(n1 - 29.667) < 0.001, f'{n1:.3f}M')
    widths = []
    for b in m.backbone.blocks:  # random 30 % neuron removal (no refit), only to test the save / reload path
        H = b.mlp.fc1.out_features; k = int(round(H * 0.7)); S = torch.randperm(H)[:k].sort().values
        f1, f2 = nn.Linear(b.mlp.fc1.in_features, k), nn.Linear(k, b.mlp.fc2.out_features)
        f1.weight.data, f1.bias.data = b.mlp.fc1.weight.data[S].clone(), b.mlp.fc1.bias.data[S].clone()
        f2.weight.data, f2.bias.data = b.mlp.fc2.weight.data[:, S].clone(), b.mlp.fc2.bias.data.clone()
        b.mlp.fc1, b.mlp.fc2 = f1, f2; widths.append(k)
    ecfg = copy.deepcopy(cfg); ecfg.model.backbone.hfd_merged = True; ecfg.model.backbone.mlp_hidden = widths
    e = build_detector(ecfg.model).eval(); load_state_dict(e, m.state_dict(), strict=True)
    with torch.no_grad():
        p, q = m.backbone(x), e.backbone(x)
    d = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(p, q))
    chk('exported config reloads strictly and matches', d < 1e-6, f'max rel diff {d:.2e}')
    ne = sum(t.numel() for t in e.parameters()) / 1e6
    chk('T params after A1 + 30 % MLP pruning = 28.604M', abs(ne - 28.604) < 0.002, f'{ne:.3f}M')


def seg_checks():
    SEG = os.path.join(ROOT, 'segmentation')
    sys.path[:0] = [SEG, ROOT]
    os.chdir(SEG)
    from mmcv import Config
    from mmseg.models import build_segmentor
    import mmseg_custom, vituar.seg  # noqa: F401
    expect = {'tiny': (38.055, [2, 5, 8, 11]), 'small': (61.691, [2, 5, 8, 11]), 'base': (141.880, [2, 5, 8, 11]),
              'large': (374.823, [5, 11, 17, 23])}
    for cfg_path in sorted(glob.glob(os.path.join(ROOT, 'configs/suim/*.py'))):
        cfg = Config.fromfile(cfg_path); cfg.model.pretrained = None
        m = build_segmentor(cfg.model)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        size = os.path.basename(cfg_path).split('_')[3]
        sra = [i for i, b in enumerate(m.backbone.blocks) if type(b.attn).__name__ == 'SRAttention']
        chk(f'build {os.path.relpath(cfg_path, ROOT)}', sra == expect[size][1] and abs(n - expect[size][0]) < 0.002,
            f'{n:.3f}M (expected {expect[size][0]}M), SRA {sra}')


if __name__ == '__main__':
    if len(sys.argv) == 1:  # MMDetection and MMSegmentation share module names: run each part in its own process
        rc = [subprocess.call([sys.executable, __file__, part]) for part in ('det', 'seg')]
        print('ALL PASS' if not any(rc) else 'SOME FAILED')
        sys.exit(int(any(rc)))
    det_checks() if sys.argv[1] == 'det' else seg_checks()
    sys.exit(0 if ok else 1)
