# ViT-Depth: ViT-UAR-T backbone + light DPT head, metric depth on FLSea-VI (UW-Depth split).
#
# Backbone: ViT-UAR-T exactly as for SUIM (DeiT-T ImageNet init; global attention in all 12 blocks with SRA 2x2 in
#   blocks 2/5/8/11; A2 rank-32 fc1; VDCF interactions). 10.07M parameters (8.96M after the A1 export merge).
# Head: DPT fusion decoder with D = 128 channels and 1x1 projections, 2.32M parameters.
# Total 12.39M as trained, 11.29M after export (UW-Depth: 15.6M).
# Input 384 x 608 keeps FLSea's 968 x 608 aspect ratio (1.59) and is divisible by 32 (24 x 38 = 912 tokens).
# Output: max_depth * sigmoid, max_depth 20 m (FLSea ground truth reaches about 19 m; most pixels are below 10 m).
# Loss: SILog (alpha 10, lambda 0.85) on valid pixels; the gradient term is off by default (ablation option).
# Optimiser: AdamW lr 1e-4, weight decay 0.05, layer decay 0.9 over the 12 blocks, head lr x10; 500-iteration warm-up,
#   then polynomial decay (power 0.9). fp16 mixed precision. 25 epochs at batch 8 (about 1,935 iterations per epoch).
# Model selection: validation (last 5 % of each training site) after every epoch, best checkpoint by abs_rel; the test
#   sites are used only for the final evaluation.
model = dict(
    backbone=dict(
        patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, drop_path_rate=0.1,
        conv_inplane=64, n_points=4, deform_num_heads=6, cmlp_ratio=0.25, deform_ratio=1.0,
        interaction_indexes=[[0, 2], [3, 5], [6, 8], [9, 11]],
        window_attn=[False] * 12, window_size=[None] * 12,
        sra_blocks=[2, 5, 8, 11], sra_ratio=2, fc1_rank=32, with_cp=False,
        pretrained='pretrained/deit_tiny_patch16_224-a1311bcf.pth'),
    head=dict(channels=128, max_depth=20.0, min_depth=1e-3, init_depth=3.0))

data = dict(
    root='datasets/FLSea-VI', train_split='train', val_split='val', test_split='test',
    input_size=(384, 608), batch_size=8, eval_batch_size=8, workers=8,
    min_depth=1e-3, max_depth=20.0,
    aug=dict(hflip=0.5, photometric=0.8, brightness=(0.8, 1.2), contrast=(0.8, 1.2), gamma=(0.9, 1.1),
             channel_gain=(0.95, 1.05)))

loss = dict(silog=dict(alpha=10.0, lam=0.85), grad_weight=0.0, grad_scales=4)

optimizer = dict(lr=1e-4, weight_decay=0.05, layer_decay=0.9, head_lr_mult=10.0, betas=(0.9, 0.999))
schedule = dict(epochs=25, warmup_iters=500, warmup_ratio=1e-3, power=0.9, min_lr_ratio=0.0)

train = dict(fp16=True, clip_grad=None, log_interval=50, val_interval=1, select_metric='abs_rel', seed=0)
# metrics: UW-Depth's (RMSE, RMSE log, SILog, MARE = abs_rel) for full / <5 m / <1 m (+ <10 m), the standard set
# (SqRel, log10, d1-d3), and ours: scale error, median-scaled metrics, boundary-region errors (relative depth jump > 5 %
# between neighbouring ground-truth pixels, dilated 2 px), error by distance band, and per test site.
evaluation = dict(ranges=[None, 10, 5, 1], min_depth=1e-3, edge_thresh=0.05, edge_dilate=2)
# test: full-resolution ground truth (608 x 968) and UW-Depth's output resolution (240 x 320); no test-time flip
test = dict(flip=False, eval_sizes=[None, (240, 320)])
