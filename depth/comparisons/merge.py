"""Combine the parts written by run_zeroshot.py (--start k --every n) into one result file.

Usage: python merge.py NAME [--starts 0 4 8 12]   (default: every part found for NAME)
"""
import argparse
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--starts', type=int, nargs='*')
ap.add_argument('--tag')
a = ap.parse_args()
parts = [pickle.load(open(p, 'rb')) for p in sorted(glob.glob(os.path.join(common.OUT, 'parts', a.name + '_part*.pkl')))]
if a.starts is not None:
    parts = [p for p in parts if p['start'] in a.starts]
assert parts and len({p['every'] for p in parts}) == 1 and len({p['start'] for p in parts}) == len(parts), 'parts do not fit'


def add(x, y):
    """Sums of nested dicts / tuples of numbers."""
    if isinstance(x, dict):
        return {k: add(x[k], y[k]) if k in x and k in y else x.get(k, y.get(k)) for k in list(x) + [k for k in y if k not in x]}
    if isinstance(x, tuple):
        return tuple(add(u, v) for u, v in zip(x, y))
    return x + y


ev = {}
for k in parts[0]['ev']:
    e = common.metrics.DepthEvaluator(ranges=[None, 10, 5, 1])
    for f in ('sums', 'counts', 'bin_acc', 'sites'):
        v = parts[0]['ev'][k][f]
        for p in parts[1:]:
            v = add(v, p['ev'][k][f])
        setattr(e, f, v)
    ev[k] = e
common.write(a.tag or a.name, parts[0]['note'], sum(p['n'] for p in parts), ev)
