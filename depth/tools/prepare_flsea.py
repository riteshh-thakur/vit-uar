"""Download and convert FLSea-VI for ViT-Depth (raw images + depth only, streamed from the Kaggle zip).

FLSea-VI (Randall & Treibitz; Kaggle viseaonlab/flsea-vi, CC BY-NC-SA 4.0) is one 90 GB zip. Only the raw images
(`imgs/*.tiff`) and the photogrammetry depth maps (`depth/*_SeaErra_abs_depth.tif`) are needed, so each member is
fetched with one HTTP range request, checked against its CRC, converted and written:
    OUT/<group>/<site>/rgb/<stem>.png      8-bit RGB, lossless PNG (968 x 608)
    OUT/<group>/<site>/depth/<stem>.png    uint16 PNG, depth in millimetres, 0 = no ground truth (lossless to 0.5 mm)
Frames without a raw image are skipped (20,493 pairs remain of 22,451 depth maps).

Splits (written to OUT/splits/, one "group/site/stem" per line):
    test.txt   the sites u_canyon and sub_pier (UW-Depth's test split, Ebner et al., ICRA 2024)
    train.txt  the other 10 sites, minus a validation tail
    val.txt    the last 5 % of the frames of each training site (in time order), after a 20-frame gap dropped from
               training so that validation frames are not near-duplicates of training frames
Re-running skips files already written, so an interrupted download resumes.

Usage: python depth/tools/prepare_flsea.py OUT [--workers 16]
"""
import argparse
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_zip import HttpRangeFile, kaggle_zip_url  # noqa: E402

DATASET = 'viseaonlab/flsea-vi'
TEST_SITES = ('u_canyon', 'sub_pier')
VAL_FRACTION, VAL_GAP = 0.05, 20


class Source:
    """Signed zip URL, refreshed when it expires (Kaggle's signed URLs last 72 h)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.url = kaggle_zip_url(DATASET)

    def refresh(self):
        with self.lock:
            self.url = kaggle_zip_url(DATASET)

    def fetch(self, start, end):
        for attempt in range(8):
            req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 403):
                    self.refresh()
                elif attempt == 7:
                    raise
            except Exception:
                if attempt == 7:
                    raise
            time.sleep(min(60, 2 ** attempt))


def read_member(src, info):
    """One range request: local header + data; returns the decompressed bytes (CRC-checked)."""
    slack = 30 + len(info.filename.encode()) + len(info.extra) + 1024
    buf = src.fetch(info.header_offset, info.header_offset + slack + info.compress_size)
    sig, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack('<IHHHHHIIIHH', buf[:30])
    assert sig == 0x04034b50, f'bad local header for {info.filename}'
    data = buf[30 + nlen + elen: 30 + nlen + elen + info.compress_size]
    if method == zipfile.ZIP_DEFLATED:
        out = zlib.decompressobj(-15).decompress(data)
    elif method == zipfile.ZIP_STORED:
        out = data
    else:
        raise ValueError(f'unsupported compression {method} for {info.filename}')
    if zlib.crc32(out) & 0xffffffff != info.CRC:
        raise IOError(f'CRC mismatch for {info.filename}')
    return out


def write_png(path, arr, level):
    tmp = path + '.tmp.png'
    if not cv2.imwrite(tmp, arr, [cv2.IMWRITE_PNG_COMPRESSION, level]):
        raise IOError(f'cannot write {path}')
    os.replace(tmp, path)


def convert_pair(src, out, rel, img_info, dep_info):
    rgb_p = os.path.join(out, rel.rsplit('/', 1)[0], 'rgb', rel.rsplit('/', 1)[1] + '.png')
    dep_p = os.path.join(out, rel.rsplit('/', 1)[0], 'depth', rel.rsplit('/', 1)[1] + '.png')
    if os.path.exists(rgb_p) and os.path.exists(dep_p):
        return 'skip'
    os.makedirs(os.path.dirname(rgb_p), exist_ok=True)
    os.makedirs(os.path.dirname(dep_p), exist_ok=True)
    if not os.path.exists(rgb_p):
        img = cv2.imdecode(np.frombuffer(read_member(src, img_info), np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.ndim == 3, f'cannot decode {img_info.filename}'
        write_png(rgb_p, img, 3)
    if not os.path.exists(dep_p):
        d = cv2.imdecode(np.frombuffer(read_member(src, dep_info), np.uint8), cv2.IMREAD_UNCHANGED)
        assert d is not None and d.ndim == 2 and d.dtype == np.float32, f'cannot decode {dep_info.filename}'
        d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        mm = np.round(np.clip(d, 0, 65.535) * 1000).astype(np.uint16)
        write_png(dep_p, mm, 6)
    return 'done'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, 'splits'), exist_ok=True)

    src = Source()
    infos = zipfile.ZipFile(HttpRangeFile(src.url)).infolist()
    by_name = {i.filename: i for i in infos}
    pairs = {}  # rel -> (img_info, depth_info)
    for i in infos:
        parts = i.filename.split('/')
        if len(parts) == 4 and parts[2] == 'imgs' and parts[3].endswith('.tiff') and parts[1] != 'calibration':
            stem = parts[3][:-5]
            dep = f'{parts[0]}/{parts[1]}/depth/{stem}_SeaErra_abs_depth.tif'
            if dep in by_name:
                pairs[f'{parts[0]}/{parts[1]}/{stem}'] = (i, by_name[dep])
    rels = sorted(pairs)
    print(f'{len(rels)} image/depth pairs in {len({r.rsplit("/", 1)[0] for r in rels})} sites', flush=True)

    # splits (time order = sorted timestamps within a site)
    splits = {'train': [], 'val': [], 'test': []}
    for site in sorted({r.rsplit('/', 1)[0] for r in rels}):
        frames = [r for r in rels if r.rsplit('/', 1)[0] == site]
        if site.split('/')[1] in TEST_SITES:
            splits['test'] += frames
            continue
        n_val = max(1, int(round(len(frames) * VAL_FRACTION)))
        splits['val'] += frames[-n_val:]
        splits['train'] += frames[:-(n_val + VAL_GAP)]
    for k, v in splits.items():
        with open(os.path.join(out, 'splits', k + '.txt'), 'w') as f:
            f.write('\n'.join(v) + '\n')
    print({k: len(v) for k, v in splits.items()}, flush=True)

    t0, done, skipped, failed = time.time(), 0, 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(convert_pair, src, out, r, *pairs[r]): r for r in rels}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                if f.result() == 'skip':
                    skipped += 1
                else:
                    done += 1
            except Exception as e:  # keep going; failures are listed and retried on the next run
                failed.append((futs[f], repr(e)))
            if n % 250 == 0 or n == len(rels):
                el = time.time() - t0
                rate = done / el if el > 0 else 0
                eta = (len(rels) - n) / rate / 60 if rate > 0 else float('nan')
                print(f'[{time.strftime("%H:%M:%S")}] {n}/{len(rels)} pairs (new {done}, already there {skipped}, '
                      f'failed {len(failed)}), {rate:.1f} pairs/s, ETA {eta:.0f} min', flush=True)
    meta = dict(source=f'https://www.kaggle.com/datasets/{DATASET}', licence='CC BY-NC-SA 4.0',
                pairs=len(rels), splits={k: len(v) for k, v in splits.items()}, test_sites=list(TEST_SITES),
                val=f'last {VAL_FRACTION:.0%} of each training site after a {VAL_GAP}-frame gap',
                rgb='8-bit PNG, raw (not SeaErra-enhanced) images', depth='uint16 PNG, millimetres, 0 = invalid',
                failed=failed)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print('failed:', len(failed), failed[:10], flush=True)
    print('DONE' if not failed else 'INCOMPLETE: run again to retry the failed pairs', flush=True)


if __name__ == '__main__':
    main()
