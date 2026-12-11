"""Match figure panels (extracted from a paper PDF) to dataset images by normalised correlation of small thumbnails."""
import glob, os, sys, json
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor

def feat(img):
    t = cv2.resize(img, (48, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = t.reshape(-1); t -= t.mean(); n = np.linalg.norm(t)
    return t / (n + 1e-6)

def load(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if im is None else feat(im)

panels, dataset_globs, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
files = sorted(f for g in dataset_globs for f in glob.glob(g))
with ThreadPoolExecutor(32) as ex:
    feats = list(ex.map(load, files))
keep = [i for i, f in enumerate(feats) if f is not None]
F = np.stack([feats[i] for i in keep]); files = [files[i] for i in keep]
res = []
for p in sorted(glob.glob(os.path.join(panels, '*.png'))):
    q = feat(cv2.imread(p, cv2.IMREAD_COLOR))
    s = F @ q; j = np.argsort(-s)[:2]
    res.append(dict(panel=os.path.basename(p), match=files[j[0]], score=float(s[j[0]]), second=float(s[j[1]])))
    print(f"{os.path.basename(p):12s} {s[j[0]]:.3f} (2nd {s[j[1]]:.3f})  {files[j[0]]}")
json.dump(res, open(out, 'w'), indent=1)
print(len(files), 'dataset images searched')
