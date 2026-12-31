"""Convert raw MADOS (Zenodo 10.5281/zenodo.10664073) into memory-mappable arrays.

Bands are stored at NATIVE resolution (no resampling baked in):
  b10.npy (N,4,240,240)  492, 560, 665, 833 nm
  b20.npy (N,6,120,120)  704, 740, 783, 865, 1614, 2202 nm
  b60.npy (N,1,40,40)    443 nm
  -> tripoe.common.mados_stack10() gives the official 11-band 10 m nearest-neighbour stack.
  cl.npy  (N,240,240) uint8 15 classes -> 0..14, unlabelled -> 255
  conf.npy (N,240,240) uint8  annotator confidence (0 none, 1 High, 2 Moderate, 3 Low)
  index.csv, stats.json, meta.json
S2A/S2B wavelength naming differences (e.g. 559 vs 560) are resolved by sorting on wavelength.
Raw files are only read, never modified.
"""
import os, re, csv, json, glob
import numpy as np
import tifffile
from tripoe.common import *

S2A_NM = {492, 560, 665, 833, 704, 740, 783, 865, 1614, 2202, 443}


def bands(folder, scene, k):
    fs = glob.glob(os.path.join(folder, f'{scene}_L2R_rhorc_*_{k}.tif'))
    fs = sorted(fs, key=lambda p: int(re.search(r'rhorc_(\d+)_', os.path.basename(p)).group(1)))
    nms = [int(re.search(r'rhorc_(\d+)_', os.path.basename(p)).group(1)) for p in fs]
    return fs, nms


def main():
    os.makedirs(PREP_MADOS, exist_ok=True)
    rows = []
    for sp in SPLITS:
        for name in read_split(os.path.join(RAW_MADOS, 'splits', f'{sp}_X.txt')):
            rows.append((name, sp))
    n = len(rows)
    mm = lambda nm, dt, shp: np.lib.format.open_memmap(os.path.join(PREP_MADOS, nm), 'w+', dt, (n,) + shp)
    b10 = mm('b10.npy', np.float32, (4, 240, 240)); b20 = mm('b20.npy', np.float32, (6, 120, 120))
    b60 = mm('b60.npy', np.float32, (1, 40, 40))
    cl = mm('cl.npy', np.uint8, (240, 240)); conf = mm('conf.npy', np.uint8, (240, 240))
    st = RunningStats(11)
    out_rows = []
    for i, (name, sp) in enumerate(rows):
        _, sid, k = name.split('_')
        scene = f'Scene_{sid}'
        d10, d20, d60 = (os.path.join(RAW_MADOS, scene, r) for r in ('10', '20', '60'))
        f10, n10 = bands(d10, scene, k); f20, n20 = bands(d20, scene, k); f60, n60 = bands(d60, scene, k)
        assert (len(f10), len(f20), len(f60)) == (4, 6, 1), (name, n10, n20, n60)
        x10 = np.stack([tifffile.imread(f) for f in f10]).astype(np.float32)
        x20 = np.stack([tifffile.imread(f) for f in f20]).astype(np.float32)
        x60 = np.stack([tifffile.imread(f) for f in f60]).astype(np.float32)
        assert x10.shape == (4, 240, 240) and x20.shape == (6, 120, 120) and x60.shape == (1, 40, 40), name
        c = tifffile.imread(os.path.join(d10, f'{scene}_L2R_cl_{k}.tif')).astype(np.uint8)
        cf = tifffile.imread(os.path.join(d10, f'{scene}_L2R_conf_{k}.tif')).astype(np.uint8)
        assert c.max() <= 15 and cf.max() <= 3, name
        b10[i] = x10; b20[i] = x20; b60[i] = x60
        cl[i] = MADOS_LUT15[c]; conf[i] = cf
        if sp == 'train':
            st.update(x10, MADOS_B10_IDX); st.update(x20, MADOS_B20_IDX); st.update(x60, MADOS_B60_IDX)
        counts = np.bincount(c.ravel(), minlength=16)
        nm_all = set(n10 + n20 + n60)
        out_rows.append({
            'idx': i, 'name': name, 'split': sp, 'scene': scene, 'patch': int(k),
            'naming': 'S2A' if nm_all == S2A_NM else 'S2B',
            'nan_px_10m': int(np.isnan(x10).any(axis=0).sum()), 'nan_px_20m': int(np.isnan(x20).any(axis=0).sum()),
            'nan_px_60m': int(np.isnan(x60).any(axis=0).sum()),
            'labelled_px': int(counts[1:].sum()), 'conf_without_label_px': int(((cf > 0) & (c == 0)).sum()),
            **{f'c{j:02d}': int(counts[j]) for j in range(1, 16)},
            **{f'conf{j}': int(((cf == j) & (c > 0)).sum()) for j in range(1, 4)},
        })
        if i % 300 == 0:
            print(f'{i}/{n}', flush=True)
    for a in (b10, b20, b60, cl, conf):
        a.flush()
    with open(os.path.join(PREP_MADOS, 'index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
    stats = {'train': st.result(), 'bands': BAND_NAMES, 'band_nm': BAND_NM,
             'note': 'stats over native-resolution pixels; NN upsampling replicates pixels uniformly, so mean/std are identical on the 10 m stack'}
    with open(os.path.join(PREP_MADOS, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    meta = {'dataset': 'MADOS', 'source': 'https://zenodo.org/records/10664073', 'n_patches': n,
            'classes': MADOS_CLASSES, 'ignore_index': IGNORE,
            'b10_nm': [492, 560, 665, 833], 'b20_nm': [704, 740, 783, 865, 1614, 2202], 'b60_nm': [443],
            'stack10_order_nm': BAND_NM,
            'conf': {'1': 'High', '2': 'Moderate', '3': 'Low'},
            'nan_policy': 'kept as NaN; fill with train mean at load time (official behaviour)'}
    with open(os.path.join(PREP_MADOS, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print('done', n)


if __name__ == '__main__':
    main()
