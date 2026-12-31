"""TriPoE: a tri-expert product of experts for floating marine debris segmentation.

Three experts classify every pixel, and their evidence is combined log-linearly:
  1. spatial expert  : SegFormer-B2 logits z, bilinearly upsampled from 1/4 resolution;
  2. spectral expert : learnable normalised-difference indices plus a light convolutional head at 10 m, logits s;
  3. soft forest     : pre-fitted, frozen soft decision forest over spectral-textural features, log-probabilities.
  output = z + softplus(g) * log_softmax(s) + w * log p_forest
g is a learned per-class weight; w is fixed to 1 unless `learn_forest_weight` is set. After each forward pass,
`last_net`, `last_spec` and `last_forest` hold the outputs of the single experts.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .soft_forest import B, SoftForest

# initial band pairs (a, b) of the indices (a - b) / (a + b); the remaining indices start at random pairs
INIT_PAIRS = [('B8', 'B4'), ('B3', 'B8'), ('B8', 'B11'), ('B8', 'B12'), ('B8A', 'B5'), ('B6', 'B4'), ('B8', 'B6'),
              ('B11', 'B12'), ('B2', 'B4'), ('B5', 'B4'), ('B8A', 'B11'), ('B3', 'B11'), ('B7', 'B5'), ('B2', 'B3')]


def _inv_softplus(v):
    return math.log(math.expm1(v))


class TriPoE(nn.Module):
    def __init__(self, net, in_ch, n_cls, indices=16, hidden=64, peak=4.0, forest=True, trees=32, depth=6,
                 learn_forest_weight=False):
        """indices=0 removes the normalised-difference layer; forest=False removes the soft forest."""
        super().__init__()
        self.net, self.K = net, indices
        self.register_buffer('mean', torch.zeros(in_ch))  # band statistics of the training split, see set_stats
        self.register_buffer('std', torch.ones(in_ch))
        u = torch.zeros(indices, in_ch); v = torch.zeros(indices, in_ch)
        g = torch.Generator().manual_seed(0)
        for k in range(indices):
            i, j = ([B[n] for n in INIT_PAIRS[k]] if k < len(INIT_PAIRS)
                    else torch.randperm(in_ch, generator=g)[:2].tolist())
            u[k, i] = peak; v[k, j] = peak
        self.spec_u, self.spec_v = nn.Parameter(u), nn.Parameter(v)
        self.spec_mlp = nn.Sequential(nn.Conv2d(in_ch + indices, hidden, 1), nn.GELU(),
                                      nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(hidden, n_cls, 1))
        self.spec_trust = nn.Parameter(torch.full((n_cls,), _inv_softplus(0.5)))
        self.forest = None
        if forest:
            self.forest = SoftForest(n_cls, trees, depth)
            self.spec_forest_trust = nn.Parameter(torch.full((n_cls,), _inv_softplus(1.0)),
                                                  requires_grad=learn_forest_weight)
        self.last_net = self.last_spec = self.last_forest = None

    def set_stats(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean)); self.std.copy_(torch.as_tensor(std))

    def reflectance(self, x):
        return (x.float() * self.std.view(1, -1, 1, 1) + self.mean.view(1, -1, 1, 1)).clamp(min=0)

    def indices(self, x):
        """Normalised differences of two soft band mixtures, (B,K,H,W)."""
        if self.K == 0:
            return x.new_zeros(x.shape[0], 0, *x.shape[2:]).float()
        r = self.reflectance(x) + 1e-4
        a = torch.einsum('kc,bchw->bkhw', torch.softmax(self.spec_u.float(), 1), r)
        b = torch.einsum('kc,bchw->bkhw', torch.softmax(self.spec_v.float(), 1), r)
        return (a - b) / (a + b)

    def forward(self, x):
        z = self.net(x)
        s = self.spec_mlp(torch.cat([x.float(), self.indices(x)], 1).to(x.dtype))
        self.last_net, self.last_spec = z, s
        out = z + (F.softplus(self.spec_trust).view(1, -1, 1, 1) * F.log_softmax(s.float(), 1)).to(z.dtype)
        if self.forest is not None:
            self.last_forest = lf = self.forest(self.reflectance(x))
            out = out + (F.softplus(self.spec_forest_trust).view(1, -1, 1, 1) * lf).to(out.dtype)
        return out
