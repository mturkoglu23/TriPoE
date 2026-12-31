"""Parameters and GPU inference time per 256 x 256 patch (batch of 8 random inputs, 5 warm-up and 20 timed passes; the
measurement is repeated 7 times and the median is reported). No data and no trained weights are needed.

  python inference_time.py configs/segformer.json configs/tripoe.json
"""
import sys, json, time
import numpy as np
import torch

from tripoe.models import build_model


@torch.no_grad()
def time_model(m, amp):
    x = torch.randn(8, 11, 256, 256, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        for _ in range(5):
            m(x)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
    return (time.time() - t) / 20 / 8 * 1000


if __name__ == '__main__':
    models = {}
    for f in sys.argv[1:]:
        cfg = json.load(open(f)); models[f] = (build_model(cfg, 11, 11).cuda().eval(), cfg['amp'])
    runs = {f: [] for f in models}
    for _ in range(7):
        for f, (m, amp) in models.items():
            runs[f].append(time_model(m, amp))
    for f, (m, _) in models.items():
        print(f'{f}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters, {np.median(runs[f]):.2f} ms per patch')
