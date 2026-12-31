"""Evaluate trained runs on the val or test split.

  python evaluate.py --runs runs/marida_tripoe/seed* --split val
  python evaluate.py --runs runs/marida_segformer/seed0 --split val --rf-probs runs/marida_rf/seed0

Writes <run>/eval_<split>.json with pooled and per-class scores, 95% scene-bootstrap intervals and the confusion matrix
of every scene, which bootstrap.py uses for paired comparisons. With --rf-probs, the softmax output of the network is
multiplied by the class probabilities of a random forest (see random_forest.py --save-probs; post-hoc geometric fusion)
and the result is written to eval_<split>_x_rf.json.
"""
import os, json, glob, argparse
import numpy as np
import torch

from tripoe.data import DATASETS
from tripoe.metrics import ConfusionMatrix, scene_bootstrap
from tripoe.models import build_model, load_checkpoint


def summarise(cms, classes, path, **info):
    """Bootstrap the per-scene confusion matrices, write the JSON file and print one line."""
    res = scene_bootstrap(cms, classes=classes)
    res['per_scene_cm'] = {k: v.tolist() for k, v in cms.items()}
    res.update(info)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, 'w'), indent=1)
    s, ci = res['point'], res['ci95']['mIoU']
    print(f"{path}: mIoU {s['mIoU']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  macro F1 {s['macroF1']:.4f}  OA {s['OA']:.4f}  "
          f"debris IoU {s['per_class']['Marine Debris']['IoU']:.4f}", flush=True)
    return res


@torch.no_grad()
def predict(model, ds, dev, batch=8, probs=None):
    """Yield (row, predicted class map) for every patch of ds."""
    for i in range(0, len(ds), batch):
        x = torch.from_numpy(np.stack([ds[j]['image'] for j in range(i, min(len(ds), i + batch))])).to(dev)
        torch.manual_seed(0)  # the NMF bases of MariNeXt are random
        out = model(x)
        if probs is not None:
            rf = torch.from_numpy(np.asarray(probs[i:i + len(x)], np.float32)).to(dev)
            out = torch.log(torch.softmax(out.float(), 1) + 1e-3) + torch.log(rf.clamp(min=0) + 1e-3)
        for k, p in enumerate(out.argmax(1).cpu().numpy()):
            yield i + k, p


def main(a):
    dev = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    runs = sorted({r for pat in a.runs for r in glob.glob(pat) if os.path.isfile(os.path.join(r, 'best_ema.pth'))})
    assert runs, 'no trained runs found'
    for run in runs:
        cfg = json.load(open(os.path.join(run, 'config.json')))
        ds = DATASETS[cfg['dataset']](a.split)
        n = len(ds.classes)
        model = load_checkpoint(build_model(cfg, 11, n).to(dev), os.path.join(run, 'best_ema.pth'), dev).eval()
        probs = np.load(os.path.join(a.rf_probs, f'probs_{a.split}.npy'), mmap_mode='r') if a.rf_probs else None
        cms = {}
        for i, p in predict(model, ds, dev, probs=probs):
            cm = cms.setdefault(ds.rows[i]['scene'], np.zeros((n, n), np.int64))
            cm += ConfusionMatrix(n).update(p, ds.lab[ds.ids[i]]).m
        summarise(cms, ds.classes, os.path.join(run, f"eval_{a.split}{'_x_rf' if a.rf_probs else ''}.json"), split=a.split)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='run folders (glob patterns allowed)')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--rf-probs', help='folder with probs_<split>.npy of a random forest')
    p.add_argument('--device')
    main(p.parse_args())
