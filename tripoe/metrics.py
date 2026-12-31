"""Pooled-pixel segmentation metrics (numpy only).

All labelled pixels of a split are pooled into one confusion matrix (rows = true class, columns = predicted class);
the macro scores average over the classes present in the labels or the predictions, as in the official MARIDA and
MADOS evaluation code. `scene_bootstrap` gives percentile intervals by resampling whole scenes.
"""
import numpy as np

IGNORE = 255


class ConfusionMatrix:
    def __init__(self, n_classes):
        self.n = n_classes
        self.m = np.zeros((n_classes, n_classes), dtype=np.int64)  # rows = true, cols = pred

    def update(self, pred, target, mask=None):
        pred = np.asarray(pred).ravel(); target = np.asarray(target).ravel()
        keep = target != IGNORE
        if mask is not None:
            keep &= np.asarray(mask).ravel().astype(bool)
        p, t = pred[keep].astype(np.int64), target[keep].astype(np.int64)
        assert p.size == 0 or (p.max() < self.n and t.max() < self.n)
        self.m += np.bincount(t * self.n + p, minlength=self.n * self.n).reshape(self.n, self.n)
        return self

    def __iadd__(self, other):
        self.m += other.m
        return self


def scores_from_cm(m, classes=None):
    m = np.asarray(m, dtype=np.float64)
    tp = np.diag(m); fp = m.sum(0) - tp; fn = m.sum(1) - tp
    support = m.sum(1); predicted = m.sum(0)
    present = (support + predicted) > 0                       # sklearn label set: y_true ∪ y_pred
    with np.errstate(divide='ignore', invalid='ignore'):
        prec = np.where(predicted > 0, tp / predicted, 0.0)  # sklearn zero_division -> 0
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
    out = {
        'mIoU': float(iou[present].mean()), 'macroF1': float(f1[present].mean()),
        'macroPrec': float(prec[present].mean()), 'macroRec': float(rec[present].mean()),
        'OA': float(tp.sum() / m.sum()) if m.sum() else float('nan'),
        'per_class': {}, 'n_pixels': int(m.sum()),
    }
    names = classes or [str(i) for i in range(len(tp))]
    for i, nm in enumerate(names):
        out['per_class'][nm] = {'IoU': float(iou[i]), 'F1': float(f1[i]), 'Prec': float(prec[i]),
                                'Rec': float(rec[i]), 'support': int(support[i])}
    return out


def scene_bootstrap(cms_by_scene, n_boot=2000, seed=0, keys=('mIoU', 'macroF1', 'OA'), per_class=True, classes=None):
    """cms_by_scene: dict scene -> (C,C) confusion matrix. Resamples scenes with replacement.
    Returns point estimate (all scenes) and 95% percentile CI for each metric and per-class IoU."""
    scenes = sorted(cms_by_scene)
    stack = np.stack([cms_by_scene[s] for s in scenes])
    point = scores_from_cm(stack.sum(0), classes)
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    pc = {c: [] for c in point['per_class']} if per_class else {}
    for _ in range(n_boot):
        idx = rng.integers(0, len(scenes), len(scenes))
        s = scores_from_cm(stack[idx].sum(0), classes)
        for k in keys:
            vals[k].append(s[k])
        for c in pc:
            # a class absent from a resample has undefined IoU -> skip that draw for that class
            if s['per_class'][c]['support'] > 0:
                pc[c].append(s['per_class'][c]['IoU'])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}
    ci_pc = {c: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v) / n_boot) if v else (None, None, 0.0)
             for c, v in pc.items()}
    return {'point': point, 'ci95': ci, 'ci95_per_class_IoU': ci_pc, 'n_scenes': len(scenes), 'n_boot': n_boot}
