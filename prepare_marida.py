"""Convert raw MARIDA (Zenodo 10.5281/zenodo.5151941) into memory-mappable arrays.

Outputs (<prepared>/marida/):
  images.npy  (N,11,256,256) float32, CHW, NaN preserved (filled at load time with train mean)
  cl15.npy    (N,256,256) uint8  15 classes -> 0..14, unlabelled -> 255
  cl11.npy    (N,256,256) uint8  official 11-class protocol -> 0..10, unlabelled -> 255
  conf.npy    (N,256,256) uint8  raw confidence (0 none, 1 High, 2 Moderate, 3 Low)
  index.csv   one row per patch (order = rows of the arrays)
  stats.json  train-split band statistics (non-NaN pixels)
Raw files are only read, never modified.
"""
import os, csv, json, datetime
import numpy as np
import tifffile
from tripoe.common import *


def main():
    os.makedirs(PREP_MARIDA, exist_ok=True)
    rows = []
    for sp in SPLITS:
        for name in read_split(os.path.join(RAW_MARIDA, 'splits', f'{sp}_X.txt')):
            rows.append((name, sp))
    n = len(rows)
    H = W = 256
    img = np.lib.format.open_memmap(os.path.join(PREP_MARIDA, 'images.npy'), 'w+', np.float32, (n, 11, H, W))
    cl15 = np.lib.format.open_memmap(os.path.join(PREP_MARIDA, 'cl15.npy'), 'w+', np.uint8, (n, H, W))
    cl11 = np.lib.format.open_memmap(os.path.join(PREP_MARIDA, 'cl11.npy'), 'w+', np.uint8, (n, H, W))
    conf = np.lib.format.open_memmap(os.path.join(PREP_MARIDA, 'conf.npy'), 'w+', np.uint8, (n, H, W))
    st = RunningStats(11)
    out_rows = []
    for i, (name, sp) in enumerate(rows):
        date, tile, k = name.split('_')
        folder = os.path.join(RAW_MARIDA, 'patches', f'S2_{date}_{tile}')
        x = tifffile.imread(os.path.join(folder, f'S2_{name}.tif'))           # (H,W,11) contiguous
        assert x.shape == (H, W, 11), (name, x.shape)
        x = np.ascontiguousarray(np.moveaxis(x, -1, 0)).astype(np.float32)
        c = tifffile.imread(os.path.join(folder, f'S2_{name}_cl.tif')).astype(np.uint8)
        cf = tifffile.imread(os.path.join(folder, f'S2_{name}_conf.tif')).astype(np.uint8)
        assert c.shape == (H, W) and cf.shape == (H, W)
        assert c.max() <= 15 and cf.max() <= 3
        img[i] = x; cl15[i] = MARIDA_LUT15[c]; cl11[i] = MARIDA_LUT11[c]; conf[i] = cf
        if sp == 'train':
            st.update(x)
        d, m, y = date.split('-')
        counts = np.bincount(c.ravel(), minlength=16)
        out_rows.append({
            'idx': i, 'name': name, 'split': sp, 'scene': f'{date}_{tile}',
            'date': datetime.date(2000 + int(y), int(m), int(d)).isoformat(), 'tile': tile,
            'patch': int(k),
            'nan_px': int(np.isnan(x).any(axis=0).sum()), 'labelled_px': int(counts[1:].sum()),
            **{f'c{j:02d}': int(counts[j]) for j in range(1, 16)},
            **{f'conf{j}': int((cf == j).sum()) for j in range(1, 4)},
        })
        if i % 200 == 0:
            print(f'{i}/{n}', flush=True)
    for a in (img, cl15, cl11, conf):
        a.flush()
    with open(os.path.join(PREP_MARIDA, 'index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
    stats = {'train': st.result(), 'bands': BAND_NAMES,
             'band_nm': BAND_NM}
    with open(os.path.join(PREP_MARIDA, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    meta = {'dataset': 'MARIDA', 'source': 'https://zenodo.org/records/5151941', 'n_patches': n,
            'shape': [11, H, W], 'classes15': MARIDA_CLASSES15, 'classes11': MARIDA_CLASSES11,
            'ignore_index': IGNORE, 'conf': {'1': 'High', '2': 'Moderate', '3': 'Low'},
            'cl11_rule': 'Waves, Cloud Shadows, Wakes, Mixed Water -> Marine Water (official agg_to_water)',
            'nan_policy': 'kept as NaN; fill with train mean at load time (official behaviour)'}
    with open(os.path.join(PREP_MARIDA, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print('done', n)


if __name__ == '__main__':
    main()
