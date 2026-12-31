"""Train TriPoE, a baseline or an ablation on MARIDA or MADOS. Only the train and val splits are read.

  python train.py --config configs/tripoe.json --dataset marida --seed 0 --pretrained weights/mit_b2/pytorch_model.bin

The run folder (default runs/<dataset>_<config>/seed<k>) receives config.json, metrics.jsonl and best_ema.pth, the
exponential moving average of the weights at the epoch with the highest validation mIoU.
"""
import os, json, time, copy, random, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info

from tripoe.common import IGNORE, ROOT
from tripoe.data import DATASETS
from tripoe.losses import class_weights, cross_entropy, lovasz_softmax
from tripoe.metrics import ConfusionMatrix, scores_from_cm
from tripoe.models import build_model
from tripoe.models.soft_forest import forest_features


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def worker_init(_):
    get_worker_info().dataset.rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)


class EMA:
    def __init__(self, model, decay):
        self.decay, self.model = decay, copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


def copy_paste(img, lab):
    """Copy-paste augmentation (VSCP) of the official MADOS code: the labelled pixels of the second half of the batch are
    pasted onto the first half, and the results are appended to the batch."""
    n = img.shape[0] // 2
    if n == 0:
        return img, lab
    src = lab[n:2 * n] != IGNORE
    return (torch.cat([img, torch.where(src[:, None], img[n:2 * n], img[:n])]),
            torch.cat([lab, torch.where(src, lab[n:2 * n], lab[:n])]))


def make_optimizer(cfg, model):
    """The decoder head and the spectral expert use a higher learning rate than the pretrained encoder."""
    head, rest = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (head if n.startswith(('decode_head', 'net.decode_head', 'spec_')) else rest).append(p)
    groups = [{'params': rest, 'lr': cfg['lr']}, {'params': head, 'lr': cfg['lr'] * cfg['head_lr_mult']}]
    opt = torch.optim.AdamW if cfg['optimizer'] == 'adamw' else torch.optim.Adam
    return opt([g for g in groups if g['params']], lr=cfg['lr'], weight_decay=cfg['weight_decay'])


def make_scheduler(cfg, opt, iters):
    """poly: linear warm-up and polynomial decay per iteration; multistep: x0.1 at the given epochs."""
    if cfg['schedule'] == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(opt, cfg['lr_steps'], gamma=0.1)
    w, total = cfg['warmup_iters'], cfg['epochs'] * iters
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / w if i < w else (1 - (i - w) / max(1, total - w)) ** 0.9)


def fit_forest(model, ds, seed, dev, per_patch=400, cap=40000):
    """Fit the soft forest on labelled training pixels: at most `per_patch` per class and patch and `cap` per class."""
    rng = np.random.default_rng(seed); X, Y = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            d = ds[i]
            f = torch.asinh(forest_features(model.reflectance(torch.as_tensor(d['image'])[None].to(dev))))
            f, lab = f[0].flatten(1).T.cpu().numpy(), d['label'].reshape(-1)
            for c in np.unique(lab[lab != IGNORE]):
                ix = np.flatnonzero(lab == c)
                if len(ix) > per_patch:
                    ix = rng.choice(ix, per_patch, replace=False)
                X.append(f[ix]); Y.append(np.full(len(ix), c))
    X, Y = np.concatenate(X), np.concatenate(Y)
    keep = []
    for c in np.unique(Y):
        ix = np.flatnonzero(Y == c)
        keep.append(rng.choice(ix, cap, replace=False) if len(ix) > cap else ix)
    keep = np.concatenate(keep)
    loss = model.forest.prefit(X[keep], Y[keep], seed=seed)
    print(f'soft forest fitted on {len(keep)} training pixels, final loss {loss:.3f}', flush=True)


@torch.no_grad()
def validate(model, loader, n_cls, dev):
    model.eval(); cm = ConfusionMatrix(n_cls)
    for b in loader:
        torch.manual_seed(0)  # the NMF bases of MariNeXt are random
        cm.update(model(b['image'].to(dev, non_blocking=True)).argmax(1).cpu().numpy(), b['label'].numpy())
    return scores_from_cm(cm.m)


def main(a):
    cfg = json.load(open(a.config))
    if a.epochs:
        cfg['epochs'] = a.epochs
    out = a.out or os.path.join(ROOT, 'runs', f'{a.dataset}_{os.path.splitext(os.path.basename(a.config))[0]}', f'seed{a.seed}')
    os.makedirs(out, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    tr, va = DATASETS[a.dataset]('train', augment=True, seed=a.seed), DATASETS[a.dataset]('val')
    if a.limit:  # quick functional check
        for d in (tr, va):
            d.rows, d.ids = d.rows[:a.limit], d.ids[:a.limit]
    n_cls, in_ch = len(tr.classes), 11
    kw = dict(num_workers=a.workers, pin_memory=dev.type == 'cuda', persistent_workers=a.workers > 0,
              worker_init_fn=worker_init if a.workers else None)
    tl = DataLoader(tr, batch_size=cfg['batch_size'], shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(a.seed), **kw)
    vl = DataLoader(va, batch_size=8, **kw)

    if cfg['model'] in ('tripoe', 'segformer', 'early_fusion') and not a.pretrained:
        print('note: --pretrained not given, the SegFormer encoder starts from random weights', flush=True)
    model = build_model(cfg, in_ch, n_cls, a.pretrained).to(dev)
    if hasattr(model, 'set_stats'):
        model.set_stats(tr.mean, tr.std)
    if cfg['model'] == 'tripoe' and cfg['forest']:
        if a.forest:
            model.forest.load_state_dict(torch.load(a.forest, map_location=dev, weights_only=True))
        else:
            clean = copy.copy(tr); clean.augment = False
            fit_forest(model, clean, a.seed, dev)
    ema = EMA(model, cfg['ema'])
    weight = class_weights(tr.class_pixel_counts()).to(dev)
    opt = make_optimizer(cfg, model); sched = make_scheduler(cfg, opt, len(tl))
    amp = cfg['amp'] and dev.type == 'cuda'
    json.dump({**cfg, 'dataset': a.dataset, 'seed': a.seed, 'classes': tr.classes, 'torch': torch.__version__},
              open(os.path.join(out, 'config.json'), 'w'), indent=1)
    print(f'{a.dataset}: {len(tr)} train / {len(va)} val patches, {n_cls} classes, '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {dev}', flush=True)

    best = -1.0
    with open(os.path.join(out, 'metrics.jsonl'), 'w') as log:
        for ep in range(1, cfg['epochs'] + 1):
            model.train(); t0, total = time.time(), 0.0
            for b in tl:
                x, y = copy_paste(b['image'].to(dev, non_blocking=True), b['label'].to(dev, non_blocking=True))
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    logits = model(x)
                    ce = loss = cross_entropy(logits.float(), y, weight)
                    if cfg['lovasz_weight']:
                        loss = loss + cfg['lovasz_weight'] * lovasz_softmax(logits, y)
                    if cfg.get('aux_weight'):  # each expert is also supervised on its own
                        for o in (model.last_net, model.last_spec, model.last_forest):
                            if o is not None:
                                loss = loss + cfg['aux_weight'] * cross_entropy(o.float(), y, weight)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                ema.update(model)
                if cfg['schedule'] == 'poly':
                    sched.step()
                total += float(ce.detach())
            if cfg['schedule'] == 'multistep':
                sched.step()
            s = validate(ema.model, vl, n_cls, dev)
            rec = {'epoch': ep, 'loss_ce': total / len(tl), 'val_mIoU': s['mIoU'], 'val_macroF1': s['macroF1'],
                   'val_debris_IoU': s['per_class']['0']['IoU'], 'time_s': round(time.time() - t0, 1)}
            if s['mIoU'] > best:
                best = s['mIoU']; torch.save(ema.model.state_dict(), os.path.join(out, 'best_ema.pth'))
            log.write(json.dumps(rec) + '\n'); log.flush()
            print(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in rec.items()), flush=True)
    print(f'best validation mIoU {best:.4f}  ->  {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--dataset', choices=sorted(DATASETS), required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', help='run folder')
    p.add_argument('--pretrained', help='ImageNet-pretrained MiT-B2 encoder (Hugging Face nvidia/mit-b2)')
    p.add_argument('--forest', help='load pre-fitted forest parameters (forests/<dataset>/seed<k>.pt) instead of fitting')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device')
    p.add_argument('--epochs', type=int, help='override the number of epochs (functional checks)')
    p.add_argument('--limit', type=int, default=0, help='use only the first N patches (functional checks)')
    main(p.parse_args())
