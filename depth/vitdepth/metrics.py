"""Depth metrics on valid ground-truth pixels (ground truth 0 = no photogrammetry depth).

1. UW-Depth's metrics (Ebner et al., ICRA 2024, Table I), the comparison target; per image, averaged over images:
     rmse      sqrt mean (p - g)^2, metres                    rmse_log  sqrt mean (log p - log g)^2
     silog     sqrt( mean(d^2) - mean(d)^2 ), d = log p - log g   ("RMSE (SILog)", no x100 factor)
     abs_rel   mean |p - g| / g                                ("MARE")
   reported for the full range and for ground truth below 5 m and 1 m (UW-Depth's ranges), plus below 10 m.
2. Standard monocular-depth metrics (Eigen et al.), per image:
     sq_rel    mean (p - g)^2 / g          log10  mean |log10 p - log10 g|
     d1/d2/d3  share of pixels with max(p/g, g/p) < 1.25, 1.25^2, 1.25^3
3. Our additional metrics:
     scale_err            |log(median p / median g)|: how far the metric scale is off (0 = exact scale)
     abs_rel_ms, rmse_ms, d1_ms
                          the same metrics after median scaling (p * median g / median p): accuracy of the depth
                          structure with the scale error removed (also the protocol of self-supervised methods such as
                          WaterMono)
     edge_abs_rel, edge_rmse
                          AbsRel / RMSE on the boundary region: valid pixels within `edge_dilate` px of a ground-truth
                          depth discontinuity (relative jump |log g(x) - log g(x')| > `edge_thresh` between neighbours).
                          Backscatter blurs object boundaries underwater, so this isolates boundary accuracy.
     bins                 AbsRel / RMSE / d1 per ground-truth distance band (0-1, 1-2, 2-5, 5-10, 10-20 m), pixels pooled
                          over all images: how accuracy degrades with distance as visibility drops.
     sites                all main metrics per test site (u_canyon, sub_pier), full range.
"""
import torch
import torch.nn.functional as F

UW_METRICS = ('rmse', 'rmse_log', 'silog', 'abs_rel')
STD_METRICS = ('sq_rel', 'log10', 'd1', 'd2', 'd3')
OUR_METRICS = ('scale_err', 'abs_rel_ms', 'rmse_ms', 'd1_ms', 'edge_abs_rel', 'edge_rmse')
METRICS = UW_METRICS + STD_METRICS + OUR_METRICS
LOWER_IS_BETTER = {'abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'silog', 'log10', 'scale_err', 'abs_rel_ms', 'rmse_ms',
                   'edge_abs_rel', 'edge_rmse'}
BINS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20))


def image_metrics(pred, gt):
    """pred, gt: 1-D tensors of valid pixels (metres)."""
    p, g = pred.double(), gt.double()
    ratio = torch.max(p / g, g / p)
    d = torch.log(p) - torch.log(g)
    s = torch.median(g) / torch.median(p)
    pm = p * s
    return dict(
        rmse=((p - g) ** 2).mean().sqrt(), rmse_log=(d ** 2).mean().sqrt(),
        silog=((d ** 2).mean() - d.mean() ** 2).clamp(min=0).sqrt(), abs_rel=((p - g).abs() / g).mean(),
        sq_rel=((p - g) ** 2 / g).mean(), log10=(torch.log10(p) - torch.log10(g)).abs().mean(),
        d1=(ratio < 1.25).double().mean(), d2=(ratio < 1.25 ** 2).double().mean(), d3=(ratio < 1.25 ** 3).double().mean(),
        scale_err=torch.log(s).abs(), abs_rel_ms=((pm - g).abs() / g).mean(), rmse_ms=((pm - g) ** 2).mean().sqrt(),
        d1_ms=(torch.max(pm / g, g / pm) < 1.25).double().mean())


def edge_mask(gt, valid, thresh=0.05, dilate=2):
    """Valid pixels near a ground-truth depth discontinuity (relative jump > thresh between 4-neighbours)."""
    lg = torch.log(gt.clamp(min=1e-6))
    e = torch.zeros_like(valid)
    jx = ((lg[:, 1:] - lg[:, :-1]).abs() > thresh) & valid[:, 1:] & valid[:, :-1]
    jy = ((lg[1:, :] - lg[:-1, :]).abs() > thresh) & valid[1:, :] & valid[:-1, :]
    e[:, 1:] |= jx; e[:, :-1] |= jx; e[1:, :] |= jy; e[:-1, :] |= jy
    if dilate > 0:
        k = 2 * dilate + 1
        e = F.max_pool2d(e[None, None].float(), k, stride=1, padding=dilate)[0, 0] > 0
    return e & valid


def range_name(cap):
    return 'full' if cap is None else f'<{cap:g}m'


class DepthEvaluator:
    def __init__(self, ranges=(None, 10, 5, 1), min_depth=1e-3, max_pred=None, edge_thresh=0.05, edge_dilate=2,
                 bins=BINS, per_site=True):
        self.ranges, self.min_depth, self.max_pred = list(ranges), min_depth, max_pred
        self.edge_thresh, self.edge_dilate, self.bins, self.per_site = edge_thresh, edge_dilate, bins, per_site
        self.sums = {range_name(r): {} for r in self.ranges}
        self.counts = {range_name(r): {} for r in self.ranges}
        self.bin_acc = {f'{lo:g}-{hi:g}m': dict(abs=0.0, sq=0.0, d1=0.0, n=0) for lo, hi in bins}
        self.sites = {}

    @staticmethod
    def _add(sums, counts, metrics):
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v)
            counts[k] = counts.get(k, 0) + 1

    def update(self, pred, gt, name=None):
        """pred, gt: (H, W) tensors at the same resolution (metres; gt 0 = invalid); name 'group/site/stem'."""
        pred = pred.float().clamp(min=self.min_depth) if self.max_pred is None else pred.float().clamp(self.min_depth, self.max_pred)
        gt = gt.float()
        valid = gt > self.min_depth
        if valid.sum() == 0:
            return
        edges = edge_mask(gt, valid, self.edge_thresh, self.edge_dilate)
        for r in self.ranges:
            m = valid if r is None else valid & (gt < r)
            if m.sum() == 0:
                continue
            rn = range_name(r)
            mt = image_metrics(pred[m], gt[m])
            em = edges & m
            if em.sum() > 0:
                pe, ge = pred[em].double(), gt[em].double()
                mt['edge_abs_rel'] = ((pe - ge).abs() / ge).mean()
                mt['edge_rmse'] = ((pe - ge) ** 2).mean().sqrt()
            self._add(self.sums[rn], self.counts[rn], mt)
            if r is None and self.per_site and name:
                site = name.rsplit('/', 1)[0].split('/')[-1]
                s = self.sites.setdefault(site, ({}, {}))
                self._add(s[0], s[1], mt)
        p, g = pred[valid].double(), gt[valid].double()
        for lo, hi in self.bins:
            b = (g >= lo) & (g < hi)
            if b.any():
                acc = self.bin_acc[f'{lo:g}-{hi:g}m']
                pb, gb = p[b], g[b]
                acc['abs'] += float(((pb - gb).abs() / gb).sum())
                acc['sq'] += float(((pb - gb) ** 2).sum())
                acc['d1'] += float((torch.max(pb / gb, gb / pb) < 1.25).sum())
                acc['n'] += int(b.sum())

    def result(self):
        out = {}
        for rn in self.sums:
            out[rn] = {k: self.sums[rn][k] / self.counts[rn][k] for k in self.sums[rn]}
            out[rn]['images'] = self.counts[rn].get('rmse', 0)
        out['bins'] = {k: dict(abs_rel=a['abs'] / a['n'], rmse=(a['sq'] / a['n']) ** 0.5, d1=a['d1'] / a['n'], pixels=a['n'])
                       for k, a in self.bin_acc.items() if a['n']}
        out['sites'] = {s: dict({k: v[0][k] / v[1][k] for k in v[0]}, images=v[1].get('rmse', 0)) for s, v in self.sites.items()}
        return out


def format_table(res):
    ranges = [k for k in res if k not in ('bins', 'sites')]
    lines = []

    def block(title, cols, rows):
        lines.append(title)
        lines.append(f"{'':>9} {'images':>6} " + ' '.join(f'{c:>12}' for c in cols))
        for name, r in rows:
            lines.append(f'{name:>9} {r.get("images", 0):>6} ' + ' '.join(
                f'{r[c]:12.4f}' if c in r else f'{"-":>12}' for c in cols))

    block('UW-Depth metrics (abs_rel = MARE)', UW_METRICS, [(n, res[n]) for n in ranges])
    block('Standard metrics', STD_METRICS, [(n, res[n]) for n in ranges])
    block('Scale / median-scaled / boundary metrics', OUR_METRICS, [(n, res[n]) for n in ranges])
    if res.get('sites'):
        block('Per test site (full range)', UW_METRICS + ('d1', 'scale_err', 'edge_abs_rel'), list(res['sites'].items()))
    if res.get('bins'):
        lines.append('Error by ground-truth distance (pixels pooled)')
        lines.append(f"{'':>9} {'pixels':>11} {'abs_rel':>9} {'rmse':>9} {'d1':>9}")
        for k, b in res['bins'].items():
            lines.append(f"{k:>9} {b['pixels']:>11} {b['abs_rel']:9.4f} {b['rmse']:9.4f} {b['d1']:9.4f}")
    return '\n'.join(lines)
