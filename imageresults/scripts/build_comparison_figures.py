"""Rebuild the base papers' qualitative figures with our results added.

Panels of the other methods are cropped from the base papers themselves (local PDFs in ../base_papers/):
  - ViT-UWA (Jia et al., IEEE TIP 2026) Fig. 5, USIS10K, 8 rows x 6 columns
        Image | GT | ViT | ViT-Adapter | ViT-CoMer | ViT-UWA ("ours" in that paper)
    -> detection_usis10k/comparison_figure.png adds a 7th column: ViT-UAR (ours)
  - ViT-UWA Fig. 4, SUIM, 4 rows x 4 columns (rows: Image | GT | ViT-Adapter | ViT-UWA)
    -> semseg_suim/<size>/comparison_figure.png adds a 5th row: ViT-UAR (ours)
  - UW-Depth (Ebner et al., ICRA 2024) Fig. 5, FLSea, 4 rows x 6 columns (RGB | GT | UW-Depth | UW-Depth error)
    -> depth_flsea/comparison_figure.png: RGB | GT | UW-Depth | ViT-Depth (ours) | UW-Depth error | ViT-Depth error
Panel positions in the ViT-UWA PDF come from `pdftohtml -xml`; each visible panel is cropped from a page render at
360 dpi (some panels are stacked image layers in the PDF). UW-Depth's figure is a single embedded image cut into equal
tiles. Every cropped panel is also saved under <task>/base_paper_panels/. Our panels are resized to the papers' panel
shape (the papers stretch every image to 4:3).
NOTE: these figures contain panels reproduced from published papers. Cite the source in the caption and check the
publisher's reuse terms before publishing them.
Usage (from vit-uar/): python imageresults/scripts/build_comparison_figures.py [--suim-size base]
"""
import argparse
import glob
import os
import re
import subprocess
import tempfile

import cv2
import numpy as np

IR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # vit-uar/imageresults
VITUWA_PDF = os.path.join(IR, 'base_papers', 'ViT-UWA_TIP2026.pdf')
UWD_PDF = os.path.join(IR, 'base_papers', 'UW-Depth_ICRA2024_arXiv2310.16750.pdf')
DPI = 360


def label_bar(width, text, h=34):
    bar = np.full((h, width, 3), 255, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(bar, text, (max(2, (width - tw) // 2), (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return bar


def side_label(height, text, w=150):
    bar = np.full((height, w, 3), 255, np.uint8)
    lines = text.split('\n')
    for i, ln in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = height // 2 + (i - (len(lines) - 1) / 2) * (th + 10) + th // 2
        cv2.putText(bar, ln, (max(2, (w - tw) // 2), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return bar


def pad(img, p=3):
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def vituwa_panels(page):
    """Crop the panels of one ViT-UWA PDF page; returns {(row, col): image} ordered by position."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdftohtml', '-xml', '-i', '-f', str(page), '-l', str(page), VITUWA_PDF, os.path.join(tmp, 'x')],
                       check=True, capture_output=True)
        xml = open(os.path.join(tmp, 'x.xml')).read()
        subprocess.run(['pdftohtml', '-xml', '-f', str(page), '-l', str(page), VITUWA_PDF, os.path.join(tmp, 'y')],
                       check=True, capture_output=True)
        xml = open(os.path.join(tmp, 'y.xml')).read()
        pw = int(re.search(r'<page number="\d+"[^>]*width="(\d+)"', xml).group(1))
        subprocess.run(['pdftoppm', '-f', str(page), '-l', str(page), '-r', str(DPI), '-png', VITUWA_PDF, os.path.join(tmp, 'p')],
                       check=True, capture_output=True)
        render = cv2.imread(glob.glob(os.path.join(tmp, 'p*.png'))[0])
    s = render.shape[1] / pw
    boxes = sorted({tuple(int(v) for v in m) for m in
                    re.findall(r'<image top="(\d+)" left="(\d+)" width="(\d+)" height="(\d+)"', xml)})

    def cluster(vals):
        out = []
        for v in sorted(set(vals)):
            if not out or v - out[-1][-1] > 5:
                out.append([v])
            else:
                out[-1].append(v)
        return {v: i for i, grp in enumerate(out) for v in grp}
    rows, cols = cluster(b[0] for b in boxes), cluster(b[1] for b in boxes)
    panels = {}
    for t, l, w, h in boxes:
        key = (rows[t], cols[l])
        crop = render[int(round(t * s)) + 2:int(round((t + h) * s)) - 2, int(round(l * s)) + 2:int(round((l + w) * s)) - 2]
        if key not in panels or crop.size > panels[key].size:
            panels[key] = crop
    return panels


def save_panels(panels, folder, names):
    os.makedirs(folder, exist_ok=True)
    for (r, c), im in panels.items():
        cv2.imwrite(os.path.join(folder, f'r{r + 1}_c{c + 1}_{names(r, c)}.png'), im)


def usis10k():
    d = os.path.join(IR, 'detection_usis10k')
    P = vituwa_panels(7)
    heads = ['Image', 'GT', 'ViT', 'ViT-Adapter', 'ViT-CoMer', 'ViT-UWA', 'ViT-UAR (ours)']
    save_panels(P, os.path.join(d, 'base_paper_panels'), lambda r, c: heads[c].replace(' ', '_'))
    ours = sorted(glob.glob(os.path.join(d, 'ours', '*.png')), key=lambda p: int(os.path.basename(p).split('_')[0]))
    ph, pw = P[(0, 0)].shape[:2]
    rows = []
    for r in range(8):
        cells = [P[(r, c)] for c in range(6)] + [cv2.resize(cv2.imread(ours[r]), (pw, ph), interpolation=cv2.INTER_AREA)]
        rows.append(np.hstack([pad(cv2.resize(x, (pw, ph))) for x in cells]))
    head = np.hstack([label_bar(pw + 6, h) for h in heads])
    fig = np.vstack(rows + [head])
    cv2.imwrite(os.path.join(d, 'comparison_figure.png'), fig)
    print('USIS10K comparison figure', fig.shape)


def suim(size):
    d = os.path.join(IR, 'semseg_suim', size)
    if not os.path.isdir(os.path.join(d, 'ours_overlay')):
        print('SUIM: no results for', size); return
    P = vituwa_panels(6)
    names = ['Image', 'GT', 'ViT-Adapter', 'ViT-UWA']
    save_panels(P, os.path.join(IR, 'semseg_suim', 'base_paper_panels'), lambda r, c: names[r].replace(' ', '_'))
    ours = sorted(glob.glob(os.path.join(d, 'ours_overlay', '*.png')), key=lambda p: int(os.path.basename(p).split('_')[0]))
    ph, pw = P[(0, 0)].shape[:2]
    rows = []
    for r, nm in enumerate(names):
        rows.append(np.hstack([side_label(ph + 6, nm)] + [pad(cv2.resize(P[(r, c)], (pw, ph))) for c in range(4)]))
    model = {'base': 'ViT-UAR-B\n(ours)', 'large': 'ViT-UAR-L\n(ours)'}.get(size, 'ViT-UAR\n(ours)')
    rows.append(np.hstack([side_label(ph + 6, model)] + [pad(cv2.resize(cv2.imread(o), (pw, ph), interpolation=cv2.INTER_AREA)) for o in ours]))
    fig = np.vstack(rows)
    cv2.imwrite(os.path.join(d, 'comparison_figure.png'), fig)
    print('SUIM comparison figure', size, fig.shape)


def flsea():
    d = os.path.join(IR, 'depth_flsea')
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdfimages', '-f', '6', '-l', '6', '-png', UWD_PDF, os.path.join(tmp, 'u')], check=True)
        # page 6 holds Fig. 5 (FLSea, 6 x 4 tiles of 4:3 -> a 2:1 image) and Fig. 6 (LizardIsland, 6 x 6 tiles)
        imgs = [cv2.imread(p) for p in glob.glob(os.path.join(tmp, 'u-*.png'))]
        fig5 = min((im for im in imgs if im is not None and im.shape[1] > 1000), key=lambda im: abs(im.shape[1] / im.shape[0] - 2))
    H, W = fig5.shape[:2]
    tw, th = W / 6, H / 4
    names = ['RGB', 'GT', 'UW-Depth', 'UW-Depth_error']
    P = {}
    for r in range(4):
        for c in range(6):
            P[(r, c)] = fig5[int(r * th) + 2:int((r + 1) * th) - 2, int(c * tw) + 2:int((c + 1) * tw) - 2]
    save_panels(P, os.path.join(d, 'base_paper_panels'), lambda r, c: names[r])
    ph, pw = P[(0, 0)].shape[:2]
    lay = os.path.join(d, 'uwdepth_layout')

    def ours(kind):
        fs = sorted(glob.glob(os.path.join(lay, f'*_{kind}.png')), key=lambda p: int(os.path.basename(p).split('_')[0]))
        return [cv2.resize(cv2.imread(f), (pw, ph), interpolation=cv2.INTER_AREA) for f in fs]
    spec = [('RGB', [P[(0, c)] for c in range(6)]), ('GT', [P[(1, c)] for c in range(6)]),
            ('UW-Depth', [P[(2, c)] for c in range(6)]), ('ViT-Depth\n(ours)', ours('ours')),
            ('UW-Depth\nerror', [P[(3, c)] for c in range(6)]), ('ViT-Depth\nerror (ours)', ours('error'))]
    rows = [np.hstack([side_label(ph + 6, nm)] + [pad(cv2.resize(x, (pw, ph))) for x in cells]) for nm, cells in spec]
    fig = np.vstack(rows)
    cv2.imwrite(os.path.join(d, 'comparison_figure.png'), fig)
    print('FLSea comparison figure', fig.shape)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--suim-size', default='base')
    a = ap.parse_args()
    usis10k()
    suim(a.suim_size)
    flsea()
