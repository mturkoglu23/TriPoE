"""Paths, class lists and small helpers shared by all scripts.

Band order (sorted by wavelength): B1(443) B2(492) B3(560) B4(665) B5(704) B6(740) B7(783) B8(833) B8A(865)
B11(1614) B12(2202). Paths can be changed with the environment variables TRIPOE_RAW_MARIDA, TRIPOE_RAW_MADOS and
TRIPOE_PREPARED.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RAW_MARIDA = os.environ.get('TRIPOE_RAW_MARIDA', os.path.join(DATA, 'MARIDA'))  # contains patches/ and splits/
RAW_MADOS = os.environ.get('TRIPOE_RAW_MADOS', os.path.join(DATA, 'MADOS'))     # contains Scene_*/ and splits/
PREP = os.environ.get('TRIPOE_PREPARED', os.path.join(DATA, 'prepared'))
PREP_MARIDA = os.path.join(PREP, 'marida')
PREP_MADOS = os.path.join(PREP, 'mados')

SPLITS = ['train', 'val', 'test']
IGNORE = 255
BAND_NAMES = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
BAND_NM = [443, 492, 560, 665, 704, 740, 783, 833, 865, 1614, 2202]

# ---------------- MARIDA ----------------
MARIDA_CLASSES15 = ['Marine Debris', 'Dense Sargassum', 'Sparse Sargassum', 'Natural Organic Material',
                    'Ship', 'Clouds', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
                    'Shallow Water', 'Waves', 'Cloud Shadows', 'Wakes', 'Mixed Water']
# Official 11-class protocol (marine-debris.github.io, agg_to_water=True):
# Waves(12), Cloud Shadows(13), Wakes(14), Mixed Water(15) -> Marine Water(7)
MARIDA_CLASSES11 = MARIDA_CLASSES15[:11]


def lut(mapping, n=256):
    """Build a uint8 lookup table from {raw_value: new_value}; unmapped -> IGNORE."""
    t = np.full(n, IGNORE, dtype=np.uint8)
    for k, v in mapping.items():
        t[k] = v
    return t


# raw 0 (unlabelled) -> IGNORE; raw c -> c-1
MARIDA_LUT15 = lut({c: c - 1 for c in range(1, 16)})
MARIDA_LUT11 = lut({**{c: c - 1 for c in range(1, 12)}, 12: 6, 13: 6, 14: 6, 15: 6})

# ---------------- MADOS ----------------
MADOS_CLASSES = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
                 'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
                 'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']
MADOS_LUT15 = lut({c: c - 1 for c in range(1, 16)})

# MADOS native groups -> index in the 11-band wavelength-sorted stack
MADOS_B10_IDX = [1, 2, 3, 7]            # 492, 560, 665, 833
MADOS_B20_IDX = [4, 5, 6, 8, 9, 10]     # 704, 740, 783, 865, 1614, 2202
MADOS_B60_IDX = [0]                     # 443


def mados_stack10(b10, b20, b60):
    """Nearest-neighbour stack to 10 m in wavelength order (identical to the official
    rasterio Resampling.nearest with integer factors). Works on (C,H,W) or (N,C,H,W)."""
    up20 = b20.repeat(2, axis=-2).repeat(2, axis=-1)
    up60 = b60.repeat(6, axis=-2).repeat(6, axis=-1)
    shape = list(b10.shape)
    shape[-3] = 11
    out = np.empty(shape, dtype=b10.dtype)
    out[..., MADOS_B10_IDX, :, :] = b10
    out[..., MADOS_B20_IDX, :, :] = up20
    out[..., MADOS_B60_IDX, :, :] = up60
    return out


class RunningStats:
    """Per-channel mean/std over non-NaN values (float64 accumulators)."""

    def __init__(self, c):
        self.n = np.zeros(c); self.s = np.zeros(c); self.ss = np.zeros(c)
        self.mn = np.full(c, np.inf); self.mx = np.full(c, -np.inf)

    def update(self, x, chans=None):  # x: (C,H,W)
        chans = range(x.shape[0]) if chans is None else chans
        for i, c in enumerate(chans):
            v = x[i][np.isfinite(x[i])].astype(np.float64)
            if v.size:
                self.n[c] += v.size; self.s[c] += v.sum(); self.ss[c] += (v * v).sum()
                self.mn[c] = min(self.mn[c], v.min()); self.mx[c] = max(self.mx[c], v.max())

    def result(self):
        mean = self.s / self.n
        std = np.sqrt(np.maximum(self.ss / self.n - mean ** 2, 0))
        return {'mean': mean.tolist(), 'std': std.tolist(), 'min': self.mn.tolist(), 'max': self.mx.tolist(),
                'n_pixels': self.n.astype(int).tolist()}


def read_split(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]
