"""UW-Depth (Ebner et al., ICRA 2024) without depth priors: the authors' null-prior weights on the FLSea-VI test set.

Weights: data/saved_models/model_e24_udfnet_lr0.0001_bs6_lrd0.9_nullpriors.pth of github.com/ebnerluca/uw_depth.
Input as in their inference.py: RGB resized to 640 x 480 (PIL default filter), scaled to [0, 1], no mean/std
normalisation; prior = zeros (N, 2, 240, 320); output = metric depth at 240 x 320. CPU only.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--every', type=int, default=1)
ap.add_argument('--threads', type=int, default=16)
ap.add_argument('--pred-dir')
a = ap.parse_args()
torch.set_num_threads(a.threads)

repo = os.path.join(common.ROOT, 'comparison_models', 'uw_depth')
sys.path.append(repo)
# the checkpoint holds the whole network, so the ImageNet weights their encoder asks for are not needed
_mnv2 = torchvision.models.mobilenet_v2
torchvision.models.mobilenet_v2 = lambda pretrained=False, **k: _mnv2(weights=None)
from depth_estimation.model.model import UDFNet  # noqa: E402

model = UDFNet(n_bins=80)
sd = torch.load(os.path.join(repo, 'data/saved_models/model_e24_udfnet_lr0.0001_bs6_lrd0.9_nullpriors.pth'),
                map_location='cpu', weights_only=True)
model.load_state_dict(sd)
model.eval()
params = sum(p.numel() for p in model.parameters()) / 1e6
print(f'UW-Depth parameters: {params:.2f}M', flush=True)


def preprocess(rgb):
    img = np.asarray(Image.fromarray(rgb).resize((640, 480)))
    return torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0


common.run('uwdepth_nullpriors', lambda x: model(x, torch.zeros(x.shape[0], 2, 240, 320))[0], preprocess,
           every=a.every, pred_dir=a.pred_dir, note=f'UW-Depth null-prior weights, {params:.2f}M parameters')
