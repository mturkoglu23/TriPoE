"""Pixel-wise random-forest baseline on the 59 spectral-textural features that the soft forest also uses.

  python random_forest.py --dataset marida --seed 0 --splits val

The forest (200 trees) is fitted on the labelled training pixels (at most 60,000 per class) with balanced class weights
multiplied by the annotator confidence (1, 2/3, 1/3). Results go to runs/<dataset>_rf/seed<k>/eval_<split>.json.
"""
import os, argparse
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier

from tripoe.common import IGNORE, BAND_NM, ROOT
from tripoe.data import DATASETS
from tripoe.metrics import ConfusionMatrix
from evaluate import summarise

B = {n: i for i, n in enumerate(['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'])}
EPS = 1e-6


def features(x):
    """x: (11,H,W) reflectance -> (59,H,W)."""
    g = lambda n: x[B[n]]
    nd = lambda a, b: (a - b) / (a + b + EPS)

    def mean_std(t, k):
        m = uniform_filter(t, k, mode='reflect')
        return m, np.sqrt(np.clip(uniform_filter(t * t, k, mode='reflect') - m * m, 0, None))
    l4, l8, l11 = BAND_NM[B['B4']], BAND_NM[B['B8']], BAND_NM[B['B11']]
    fac = (l8 - l4) / (l11 - l4)
    ndvi, ndwi = nd(g('B8'), g('B4')), nd(g('B3'), g('B8'))
    fai = g('B8') - (g('B4') + (g('B11') - g('B4')) * fac)
    fdi = g('B8') - (g('B6') + (g('B11') - g('B6')) * fac * 10)  # Biermann et al. 2020
    f = [ndvi, ndwi, fai, fdi, nd(g('B8'), g('B11')), nd(g('B11') + g('B4'), g('B8') + g('B2')),
         np.cbrt(np.clip((1 - g('B2')) * (1 - g('B3')) * (1 - g('B4')), 0, None)), g('B8') - g('B4')]
    for t in (g('B2'), g('B4'), g('B8'), g('B11'), ndvi, fdi):
        f += mean_std(t, 5)
    f += [g('B8') / (g('B8') + g('B4') + EPS), nd(g('B8'), g('B12')), nd(g('B6'), g('B4')), g('B8') / (g('B2') + EPS)]
    for t in (g('B8'), fdi, ndvi, ndwi):
        for k in (3, 11):
            m, s = mean_std(t, k)
            f += [m, s, t - m]
    f = np.concatenate([x, np.stack(f)]).astype(np.float32)
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


def training_pixels(ds, cap, rng):
    F, Y, C = [], [], []
    for j in ds.ids:
        x, valid = ds.filled(j)
        lab = np.asarray(ds.lab[j]).astype(np.int64)
        m = (lab != IGNORE) & valid
        if m.any():
            F.append(features(x)[:, m].T); Y.append(lab[m]); C.append(np.asarray(ds.conf[j])[m])
    F, Y, C = np.concatenate(F), np.concatenate(Y), np.concatenate(C)
    keep = [np.nonzero(Y == c)[0] for c in range(len(ds.classes))]
    keep = np.sort(np.concatenate([ix if len(ix) <= cap else rng.choice(ix, cap, replace=False) for ix in keep]))
    return F[keep], Y[keep], C[keep]


def main(a):
    tr = DATASETS[a.dataset]('train'); n = len(tr.classes)
    X, y, conf = training_pixels(tr, a.cap, np.random.default_rng(a.seed))
    count = np.bincount(y, minlength=n).astype(np.float64)
    weight = (count.sum() / (n * np.maximum(count, 1)))[y] * np.array([1, 1, 2 / 3, 1 / 3])[np.clip(conf, 0, 3)]
    rf = RandomForestClassifier(n_estimators=a.trees, max_features='sqrt', n_jobs=a.jobs, random_state=a.seed)
    rf.fit(X, y, sample_weight=weight)
    print(f'random forest fitted on {len(y)} training pixels', flush=True)
    out = a.out or os.path.join(ROOT, 'runs', f'{a.dataset}_rf', f'seed{a.seed}')
    os.makedirs(out, exist_ok=True)
    for split in a.splits:
        ds = DATASETS[a.dataset](split); cms = {}; store = None
        for i in range(0, len(ds), 16):
            js = ds.ids[i:i + 16]
            f = np.stack([features(ds.filled(j)[0]) for j in js])            # (b,59,H,W)
            b, _, H, W = f.shape
            p = np.zeros((b * H * W, n), np.float32)
            p[:, rf.classes_] = rf.predict_proba(f.transpose(0, 2, 3, 1).reshape(-1, f.shape[1]))
            p = p.reshape(b, H, W, n).transpose(0, 3, 1, 2).astype(np.float16)
            if a.save_probs:
                if store is None:
                    store = np.lib.format.open_memmap(os.path.join(out, f'probs_{split}.npy'), 'w+', np.float16,
                                                      (len(ds), n, H, W))
                store[i:i + b] = p
            for k, j in enumerate(js):
                cm = cms.setdefault(ds.rows[i + k]['scene'], np.zeros((n, n), np.int64))
                cm += ConfusionMatrix(n).update(p[k].argmax(0), ds.lab[j]).m
        summarise(cms, ds.classes, os.path.join(out, f'eval_{split}.json'), split=split)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=sorted(DATASETS), required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--splits', nargs='+', choices=['val', 'test'], default=['val'])
    p.add_argument('--trees', type=int, default=200)
    p.add_argument('--cap', type=int, default=60000, help='maximum number of training pixels per class')
    p.add_argument('--save-probs', action='store_true', help='also store the class probabilities of every pixel')
    p.add_argument('--jobs', type=int, default=-1)
    p.add_argument('--out')
    main(p.parse_args())
