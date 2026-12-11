"""General-purpose metric depth models, zero-shot (never trained on underwater images), on the FLSea-VI test set.

    --model dav2-s | dav2-l    Depth Anything V2 (Yang et al., NeurIPS 2024), metric indoor weights (Hypersim, 20 m
                               range, the released metric range closest to FLSea's), Hugging Face transformers
    --model unidepth-s | unidepth-l   UniDepth V2 (Piccinelli et al., 2025), image only (camera is predicted)
Each model uses its own released preprocessing. Weights in comparison_models/weights. GPU if visible, else CPU.
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['dav2-s', 'dav2-l', 'unidepth-s', 'unidepth-l'])
ap.add_argument('--every', type=int, default=1)
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--threads', type=int, default=16)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--pred-dir')
a = ap.parse_args()
torch.set_num_threads(a.threads)
W = os.path.join(common.ROOT, 'comparison_models', 'weights')

if a.model.startswith('dav2'):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    d = os.path.join(W, f'Depth-Anything-V2-Metric-Indoor-{"Small" if a.model.endswith("s") else "Large"}-hf')
    proc = AutoImageProcessor.from_pretrained(d, local_files_only=True)
    net = AutoModelForDepthEstimation.from_pretrained(d, local_files_only=True, dtype=torch.float32).eval()

    def preprocess(rgb):
        return proc(images=rgb, return_tensors='pt')['pixel_values'][0]

    def predict(x):
        return net(pixel_values=x).predicted_depth[:, None]
else:
    for m in ('wandb',):  # imported for training logs only
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.path.append(os.path.join(common.ROOT, 'comparison_models', 'unidepth'))
    from safetensors.torch import load_file
    from unidepth.models.unidepthv2 import UniDepthV2
    d = os.path.join(W, f'unidepth-v2-vit{"s" if a.model.endswith("s") else "l"}14')
    with open(os.path.join(d, 'config.json')) as f:
        net = UniDepthV2(json.load(f))
    info = net.load_state_dict(load_file(os.path.join(d, 'model.safetensors')), strict=False)
    print('missing', info.missing_keys, 'unexpected', info.unexpected_keys)
    net.interpolation_mode = 'bilinear'
    net.eval()

    def preprocess(rgb):
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)

    def predict(x):
        return net.infer(x)['depth']

net = net.to(common.DEVICE)
params = sum(p.numel() for p in net.parameters()) / 1e6
common.run(a.model, predict, preprocess, batch_size=a.batch, workers=a.workers, every=a.every, start=a.start, pred_dir=a.pred_dir,
           note=f'zero-shot, {params:.2f}M parameters')
