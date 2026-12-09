"""Convert the official SUIM release into the Pascal-VOC layout used by the ViT-UAR / ViT-UWA SUIM configs.

Input  (official SUIM, https://irvlab.cs.umn.edu/resources/suim-dataset):
    SUIM_ROOT/train_val/images/*.jpg   SUIM_ROOT/train_val/masks/*.bmp
    SUIM_ROOT/TEST/images/*.jpg        SUIM_ROOT/TEST/masks/*.bmp
Output (OUT, e.g. datasets/SUIM):
    Images/<name>.jpg   Label/<name>.png (class index 0..7)   ImageSets/Segmentation/{train,val,test}.txt
Class index from the RGB mask colour code, each channel thresholded at 128: index = 4*R + 2*G + B, i.e.
    0 BW waterbody, 1 HD human divers, 2 PF plants/sea-grass, 3 WR wrecks/ruins, 4 RO robots, 5 RI reefs/invertebrates,
    6 FV fish/vertebrates, 7 SR sea-floor/rocks  (the SUIMDataset class order).
Masks that already hold class indices 0..7 (as in some mirrors) are used as they are.
Pairs whose mask size differs from the image are skipped and listed. val.txt = test.txt, as in the authors' configs.
Usage: python tools/prepare_suim.py SUIM_ROOT OUT
"""
import os
import shutil
import sys

import numpy as np
from PIL import Image


def convert(src_img_dir, src_mask_dir, out, names_out):
    skipped = []
    for f in sorted(os.listdir(src_img_dir)):
        name, ext = os.path.splitext(f)
        if ext.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        mask_path = next((os.path.join(src_mask_dir, name + e) for e in ('.bmp', '.png', '.BMP')
                          if os.path.exists(os.path.join(src_mask_dir, name + e))), None)
        if mask_path is None:
            skipped.append((name, 'no mask'))
            continue
        img = Image.open(os.path.join(src_img_dir, f))
        rgb = np.array(Image.open(mask_path).convert('RGB'))
        if rgb.shape[:2] != (img.height, img.width):
            skipped.append((name, f'mask {rgb.shape[1]}x{rgb.shape[0]} vs image {img.width}x{img.height}'))
            continue
        if rgb.max() <= 7:  # some mirrors already store the class index (replicated over the 3 channels)
            label = rgb[..., 0]
        else:               # official release: RGB colour code
            b = (rgb >= 128).astype(np.uint8)
            label = 4 * b[..., 0] + 2 * b[..., 1] + b[..., 2]
        Image.fromarray(label.astype(np.uint8)).save(os.path.join(out, 'Label', name + '.png'))
        if ext.lower() in ('.jpg', '.jpeg'):
            shutil.copy(os.path.join(src_img_dir, f), os.path.join(out, 'Images', name + '.jpg'))
        else:
            img.convert('RGB').save(os.path.join(out, 'Images', name + '.jpg'), quality=95)
        names_out.append(name)
    return skipped


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1:]
    for d in ('Images', 'Label', 'ImageSets/Segmentation'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    splits = {}
    for split, sub in (('train', 'train_val'), ('test', 'TEST')):
        names = []
        skipped = convert(os.path.join(src, sub, 'images'), os.path.join(src, sub, 'masks'), out, names)
        splits[split] = names
        print(f'{split}: {len(names)} images' + (f', {len(skipped)} skipped' if skipped else ''))
        for n, why in skipped:
            print(f'  skipped {n}: {why}')
    splits['val'] = splits['test']
    for split, names in splits.items():
        with open(os.path.join(out, 'ImageSets/Segmentation', split + '.txt'), 'w') as fh:
            fh.write('\n'.join(names) + '\n')


if __name__ == '__main__':
    main()
