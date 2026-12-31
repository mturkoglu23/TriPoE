"""Paired bootstrap comparison of two models from their eval_<split>.json files (no inference).

  python bootstrap.py --a runs/marida_tripoe --b runs/marida_segformer --seeds 0 1 2 3 4 --split test --hierarchical

Differences are A - B on seed-pooled confusion matrices. The scene interval resamples the scenes with replacement, with
the same draw for both models; the hierarchical interval also resamples the seeds of each model independently. Also
reported: the exact two-sided Wilcoxon signed-rank p over seeds and the number of cross-seed pairs in which A is higher.
"""
import os, json, argparse
import numpy as np
from scipy.stats import wilcoxon

from tripoe.metrics import scores_from_cm


def load(folder, seeds, name):
    return [json.load(open(os.path.join(folder, f'seed{s}', name))) for s in seeds]


def stack(results, scenes):
    """(seeds, scenes, C, C)"""
    return np.array([[r['per_scene_cm'][s] for s in scenes] for r in results], dtype=np.float64)


def main(a):
    RA = load(a.a, a.seeds, f'eval_{a.split}.json')
    RB = load(a.b, a.seeds, a.b_file or f'eval_{a.split}.json')
    classes, scenes = list(RA[0]['point']['per_class']), sorted(RA[0]['per_scene_cm'])
    assert all(sorted(r['per_scene_cm']) == scenes for r in RA + RB), 'the runs cover different scenes'
    names = ['mIoU', 'macro F1', 'debris IoU'] + ([f'IoU {c}' for c in classes] if a.per_class else [])

    def metrics(cm):
        s = scores_from_cm(cm)
        iou = [v['IoU'] for v in s['per_class'].values()]
        return np.array([s['mIoU'], s['macroF1'], iou[classes.index('Marine Debris')]] + (iou if a.per_class else []))
    A, C = stack(RA, scenes), stack(RB, scenes)
    As, Cs, J, R = A.sum(0), C.sum(0), len(scenes), len(a.seeds)
    point = metrics(As.sum(0)) - metrics(Cs.sum(0))

    rng = np.random.default_rng(a.rng)
    draws = [rng.integers(0, J, J) for _ in range(a.n)]
    lo, hi = np.percentile([metrics(As[i].sum(0)) - metrics(Cs[i].sum(0)) for i in draws], [2.5, 97.5], axis=0)
    if a.hierarchical:
        rng = np.random.default_rng(a.rng)
        draws = [(rng.integers(0, R, R), rng.integers(0, R, R), rng.integers(0, J, J)) for _ in range(a.n)]
        hlo, hhi = np.percentile([metrics(A[i][:, j].sum((0, 1))) - metrics(C[k][:, j].sum((0, 1)))
                                  for i, k, j in draws], [2.5, 97.5], axis=0)
    print(f'{a.a} - {a.b} | {a.split} | {J} scenes | seeds {a.seeds} | {a.n} replicates')
    for k, n in enumerate(names):
        print(f'  {n:30s} {point[k]:+.4f}  scene [{lo[k]:+.4f}, {hi[k]:+.4f}]'
              + (f'  hierarchical [{hlo[k]:+.4f}, {hhi[k]:+.4f}]' if a.hierarchical else ''))
    for n, get in (('mIoU', lambda r: r['point']['mIoU']),
                   ('debris IoU', lambda r: r['point']['per_class']['Marine Debris']['IoU'])):
        x, y = np.array([get(r) for r in RA]), np.array([get(r) for r in RB])
        p = f'{wilcoxon(x, y, method="exact").pvalue:.4f}' if R > 1 else 'n/a'
        print(f'  seeds, {n}: A {x.mean():.4f}, B {y.mean():.4f}, Wilcoxon p {p}, '
              f'A higher in {int((x[:, None] > y).sum())}/{R * R} pairs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--a', required=True, help='folder with seed<k>/ subfolders')
    p.add_argument('--b', required=True)
    p.add_argument('--b-file', help='evaluation file of B, e.g. eval_test_x_rf.json')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--hierarchical', action='store_true')
    p.add_argument('--per-class', action='store_true')
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--rng', type=int, default=0)
    main(p.parse_args())
