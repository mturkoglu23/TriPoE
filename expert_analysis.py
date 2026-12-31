"""Validation scores of the single experts of TriPoE and of their partial products, and the share of unlabelled pixels
that the full model assigns to each class.

  python expert_analysis.py --runs runs/marida_tripoe/seed*
"""
import os, json, glob, argparse
import numpy as np
import torch
import torch.nn.functional as F

from tripoe.common import IGNORE
from tripoe.data import DATASETS
from tripoe.metrics import ConfusionMatrix, scores_from_cm
from tripoe.models import build_model, load_checkpoint


@torch.no_grad()
def analyse(run, dev, batch=8):
    cfg = json.load(open(os.path.join(run, 'config.json')))
    ds = DATASETS[cfg['dataset']]('val'); n = len(ds.classes)
    m = load_checkpoint(build_model(cfg, 11, n).to(dev), os.path.join(run, 'best_ema.pth'), dev).eval()
    g = F.softplus(m.spec_trust).view(1, -1, 1, 1); w = F.softplus(m.spec_forest_trust).view(1, -1, 1, 1)
    cms, unlabelled = {}, np.zeros(n, np.int64)
    for i in range(0, len(ds), batch):
        items = [ds[j] for j in range(i, min(len(ds), i + batch))]
        lab = np.stack([d['label'] for d in items])
        full = m(torch.from_numpy(np.stack([d['image'] for d in items])).to(dev))
        z, s, f = m.last_net, F.log_softmax(m.last_spec, 1), m.last_forest
        outputs = {'spatial expert': z, 'spectral expert': s, 'soft forest': f, 'spatial + spectral': z + g * s,
                   'spatial + forest': z + w * f, 'TriPoE': full}
        for k, o in outputs.items():
            pred = o.argmax(1).cpu().numpy()
            cms.setdefault(k, ConfusionMatrix(n)).update(pred, lab)
        unlabelled += np.bincount(pred[lab == IGNORE], minlength=n)
    print(run)
    for k, cm in cms.items():
        r = scores_from_cm(cm.m, ds.classes)
        print(f"  {k:20s} mIoU {r['mIoU']:.4f}  macro F1 {r['macroF1']:.4f}  debris IoU {r['per_class']['Marine Debris']['IoU']:.4f}")
    share = unlabelled / unlabelled.sum()
    print('  unlabelled pixels:', ', '.join(f'{c} {100 * v:.3f}%' for c, v in zip(ds.classes, share)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    for r in sorted({r for pat in a.runs for r in glob.glob(pat)}):
        analyse(r, a.device)
