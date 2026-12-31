"""Datasets over the arrays written by prepare_marida.py and prepare_mados.py.

Each item is a dict with
  image  float32 (11,H,W)  NaN filled with the train mean, then standardised with the train mean/std
  label  int64   (H,W)     class index, 255 for unlabelled pixels
Normalisation statistics always come from the training split (stats.json). Training augmentation is a random flip and
a random rotation by a multiple of 90 degrees, as in the official MADOS code.
"""
import os, csv, json
import numpy as np
from .common import (PREP_MARIDA, PREP_MADOS, MARIDA_CLASSES11, MADOS_CLASSES, mados_stack10)


def _augment(arrays, rng):
    f = [1, 0, -1, 2, 2][rng.integers(0, 5)]
    k = rng.integers(0, 4) if rng.random() < 0.8 else 0
    out = []
    for a in arrays:
        if f in (0, 1):
            a = np.flip(a, axis=a.ndim - 2 + f)
        elif f == -1:
            a = a[..., ::-1, ::-1]
        a = np.rot90(a, k, axes=(a.ndim - 2, a.ndim - 1))
        out.append(np.ascontiguousarray(a))
    return out


class SegmentationDataset:
    """Memory-mapped arrays are re-opened after pickling, so DataLoader workers never copy them."""
    root = classes = arrays = None

    def __init__(self, split, augment=False, seed=0):
        with open(os.path.join(self.root, 'index.csv')) as f:
            self.rows = [r for r in csv.DictReader(f) if r['split'] == split]
        self.ids = np.array([int(r['idx']) for r in self.rows])
        self._open()
        st = json.load(open(os.path.join(self.root, 'stats.json')))['train']
        self.mean, self.std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
        self.augment, self.rng = augment, np.random.default_rng(seed)

    def _open(self):
        for attr, name in self.arrays.items():
            setattr(self, attr, np.load(os.path.join(self.root, name), mmap_mode='r'))

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in self.arrays}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.rows)

    def reflectance(self, j):
        """Raw 11-band stack (11,H,W) of array row j; missing values are NaN."""
        raise NotImplementedError

    def filled(self, j):
        """Reflectance with NaN replaced by the train mean, and the mask of pixels valid in all bands."""
        raw = self.reflectance(j).astype(np.float32)
        ok = np.isfinite(raw)
        return np.where(ok, raw, self.mean.reshape(-1, 1, 1)), ok.all(0)

    def __getitem__(self, i):
        j = self.ids[i]
        x = self.filled(j)[0]
        x = ((x - self.mean.reshape(-1, 1, 1)) / self.std.reshape(-1, 1, 1)).astype(np.float32)
        arrs = [x, np.asarray(self.lab[j])]
        if self.augment:
            arrs = _augment(arrs, self.rng)
        return {'image': arrs[0], 'label': arrs[1].astype(np.int64)}

    def class_pixel_counts(self):
        """Labelled pixels per class over the split."""
        raise NotImplementedError

    def _raw_counts(self):
        cols = [f'c{j:02d}' for j in range(1, 16)]
        return np.array([[int(r[c]) for c in cols] for r in self.rows]).sum(0)


class Marida(SegmentationDataset):
    """Official 11-class protocol: Waves, Cloud Shadows, Wakes and Mixed Water are merged into Marine Water."""
    root, classes = PREP_MARIDA, MARIDA_CLASSES11
    arrays = {'img': 'images.npy', 'lab': 'cl11.npy', 'conf': 'conf.npy'}

    def reflectance(self, j):
        return np.asarray(self.img[j])

    def class_pixel_counts(self):
        c = self._raw_counts()
        return np.concatenate([c[:6], [c[6] + c[11:15].sum()], c[7:11]])


class Mados(SegmentationDataset):
    """Bands are stored at native resolution and stacked to 10 m with nearest-neighbour upsampling."""
    root, classes = PREP_MADOS, MADOS_CLASSES
    arrays = {'b10': 'b10.npy', 'b20': 'b20.npy', 'b60': 'b60.npy', 'lab': 'cl.npy', 'conf': 'conf.npy'}

    def reflectance(self, j):
        return mados_stack10(np.asarray(self.b10[j]), np.asarray(self.b20[j]), np.asarray(self.b60[j]))

    def class_pixel_counts(self):
        return self._raw_counts()


DATASETS = {'marida': Marida, 'mados': Mados}
