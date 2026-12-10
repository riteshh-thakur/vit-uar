"""FLSea-VI dataset for ViT-Depth (layout written by depth/tools/prepare_flsea.py).

    root/<group>/<site>/rgb/<stem>.png     raw RGB, 968 x 608
    root/<group>/<site>/depth/<stem>.png   uint16 millimetres, 0 = no ground truth
    root/splits/{train,val,test}.txt       "group/site/stem" per line

Training: the image is resized to the network input (default 384 x 608, the sensor's 1.59 aspect ratio, divisible
by 32) and the depth map is resized with nearest neighbour, so holes stay holes and no depth values are invented.
Resizing the whole frame (no crop or scale jitter) keeps the field of view, and hence the metric scale, the same as
at test time.

Augmentation is chosen for underwater images: red light fades with distance, so colour carries depth information.
Brightness, contrast and gamma are changed equally on all three channels (channel ratios preserved), and per-channel
gains are kept small (+-5 %, a white-balance change). No hue or saturation jitter, and no vertical flip.

Evaluation returns the full-resolution ground truth; predictions are upsampled to it.
"""
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f'cannot read {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_depth(path):
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise IOError(f'cannot read {path}')
    return d.astype(np.float32) / 1000.0


def normalize(img_uint8):
    x = (img_uint8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class FLSeaDepth(Dataset):
    def __init__(self, root, split, input_size=(384, 608), train=False, aug=None, max_items=None):
        self.root, self.train, self.input_size = root, train, tuple(input_size)
        split_file = split if os.path.isabs(split) else os.path.join(root, 'splits', split + '.txt')
        with open(split_file) as f:
            self.items = [l.strip() for l in f if l.strip()]
        if max_items:
            self.items = self.items[:max_items]
        self.aug = dict(hflip=0.5, photometric=0.8, brightness=(0.8, 1.2), contrast=(0.8, 1.2), gamma=(0.9, 1.1),
                        channel_gain=(0.95, 1.05))
        self.aug.update(aug or {})

    def __len__(self):
        return len(self.items)

    def paths(self, rel):
        site, stem = rel.rsplit('/', 1)
        return (os.path.join(self.root, site, 'rgb', stem + '.png'),
                os.path.join(self.root, site, 'depth', stem + '.png'))

    def _photometric(self, img):
        a = self.aug
        x = img.astype(np.float32) / 255.0
        x = x * random.uniform(*a['brightness'])
        m = x.mean()
        x = (x - m) * random.uniform(*a['contrast']) + m
        x = np.clip(x, 0, 1) ** random.uniform(*a['gamma'])
        x = x * np.array([random.uniform(*a['channel_gain']) for _ in range(3)], np.float32)
        return (np.clip(x, 0, 1) * 255.0).astype(np.uint8)

    def __getitem__(self, i):
        rel = self.items[i]
        rgb_p, dep_p = self.paths(rel)
        img, depth = read_rgb(rgb_p), read_depth(dep_p)
        h, w = self.input_size
        img_in = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if not self.train:
            return dict(img=normalize(img_in), depth=torch.from_numpy(depth)[None], name=rel)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        if random.random() < self.aug['hflip']:
            img_in, depth = img_in[:, ::-1], depth[:, ::-1]
        if random.random() < self.aug['photometric']:
            img_in = self._photometric(img_in)
        return dict(img=normalize(np.ascontiguousarray(img_in)), depth=torch.from_numpy(depth.copy())[None], name=rel)
