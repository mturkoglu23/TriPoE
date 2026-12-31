"""Soft decision forest over 59 hand-crafted spectral-textural features (full resolution).

Features: 11 bands, 8 spectral indices, 5x5 mean/std of six channels, 4 further indices, and 3x3 / 11x11 mean, std and
residual of B8, FDI, NDVI and NDWI. They are computed in torch from de-standardised reflectances.
Trees use soft routing (Kontschieder et al., ICCV 2015):
  node n : d_n = sigmoid(s_n * (softmax(u_n) . f_hat - theta_n))
  leaf l : mu_l = product of d or (1 - d) along the path,   p(y|x) = 1/T sum_t sum_l mu_l softmax(pi_l)
with f_hat the standardised asinh(f). The forest is fitted on labelled training pixels before the network is trained
(`prefit`) and is then frozen.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

B = {n: i for i, n in enumerate(['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'])}
BAND_NM = [443, 490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190]  # nominal wavelengths used in FAI and FDI
N_FEATURES = 59
EPS = 1e-6


def _box(t, k):
    p = k // 2
    return F.avg_pool2d(F.pad(t, (p, p, p, p), mode='reflect'), k, 1)


def forest_features(x):
    """x: (B,11,H,W) reflectance -> (B,59,H,W)."""
    g = lambda n: x[:, B[n]:B[n] + 1]
    nd = lambda a, b: (a - b) / (a + b + EPS)
    l4, l8, l11 = BAND_NM[B['B4']], BAND_NM[B['B8']], BAND_NM[B['B11']]
    fac = (l8 - l4) / (l11 - l4)
    ndvi, ndwi = nd(g('B8'), g('B4')), nd(g('B3'), g('B8'))
    fai = g('B8') - (g('B4') + (g('B11') - g('B4')) * fac)
    fdi = g('B8') - (g('B6') + (g('B11') - g('B6')) * fac * 10)
    ndmi = nd(g('B8'), g('B11'))
    bsi = nd(g('B11') + g('B4'), g('B8') + g('B2'))
    si = torch.clamp((1 - g('B2')) * (1 - g('B3')) * (1 - g('B4')), min=0).pow(1 / 3)
    nrd = g('B8') - g('B4')
    f = [x, ndvi, ndwi, fai, fdi, ndmi, bsi, si, nrd]

    def mean_std(t, k):
        m = _box(t, k)
        return m, (_box(t * t, k) - m * m).clamp(min=0).sqrt()
    for t in (g('B2'), g('B4'), g('B8'), g('B11'), ndvi, fdi):
        f += list(mean_std(t, 5))
    f += [g('B8') / (g('B8') + g('B4') + EPS), nd(g('B8'), g('B12')), nd(g('B6'), g('B4')), g('B8') / (g('B2') + EPS)]
    for t in (g('B8'), fdi, ndvi, ndwi):
        for k in (3, 11):
            m, s = mean_std(t, k)
            f += [m, s, t - m]
    return torch.cat(f, 1)


class SoftForest(nn.Module):
    def __init__(self, n_cls, trees=32, depth=6, peak=6.0, seed=0):
        super().__init__()
        self.T, self.D, self.n_cls = trees, depth, n_cls
        nodes = 2 ** depth - 1
        g = torch.Generator().manual_seed(seed)
        u = torch.zeros(trees, nodes, N_FEATURES)
        u.scatter_(2, torch.randint(0, N_FEATURES, (trees, nodes), generator=g).unsqueeze(-1), peak)  # one feature per node
        self.split_u = nn.Parameter(u)
        self.split_theta = nn.Parameter(0.5 * torch.randn(trees, nodes, generator=g))
        self.split_scale = nn.Parameter(torch.full((trees, nodes), 2.0))
        self.leaf = nn.Parameter(torch.zeros(trees, 2 ** depth, n_cls))
        self.bn = nn.BatchNorm2d(N_FEATURES, affine=False)  # holds the feature mean/variance of the fitting pixels
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)  # always in evaluation mode: the feature standardisation is fixed

    def prefit(self, X, y, lr=1e-2, steps=3000, batch=4096, seed=0):
        """Fit on pixels X = asinh(features), (N,59), with labels y: class-balanced NLL and AdamW; then freeze."""
        dev = self.leaf.device
        X = torch.as_tensor(X, dtype=torch.float32, device=dev)
        y = torch.as_tensor(y, device=dev).long()
        self.bn.running_mean.copy_(X.mean(0)); self.bn.running_var.copy_(X.var(0))
        Z = (X - self.bn.running_mean) / (self.bn.running_var + self.bn.eps).sqrt()
        weight = len(y) / (self.n_cls * torch.bincount(y, minlength=self.n_cls).float().clamp(min=1))
        params = [self.split_u, self.split_theta, self.split_scale, self.leaf]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        g = torch.Generator(device='cpu').manual_seed(seed)
        for _ in range(steps):
            ix = torch.randint(0, len(y), (batch,), generator=g).to(dev)
            logp = torch.log((self._route(Z[ix, :, None, None], 0, self.T) / self.T).clamp(min=1e-6))[:, :, 0, 0]
            loss = F.nll_loss(logp, y[ix], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
        for p in params:
            p.requires_grad_(False)
            p.grad = None
        return float(loss)

    def _route(self, f, t0, t1):
        """Sum over trees t0..t1 of the class probabilities at every pixel of the standardised features f."""
        h = torch.einsum('tnf,bfhw->btnhw', torch.softmax(self.split_u[t0:t1], -1), f)
        sc, th = self.split_scale[t0:t1], self.split_theta[t0:t1]
        d = torch.sigmoid(sc[None, :, :, None, None] * (h - th[None, :, :, None, None]))
        mu = torch.ones_like(d[:, :, :1])
        for lv in range(self.D):
            dl = d[:, :, 2 ** lv - 1:2 ** (lv + 1) - 1]
            mu = torch.stack([mu * dl, mu * (1 - dl)], 3).flatten(2, 3)
        return torch.einsum('btlhw,tlc->bchw', mu, torch.softmax(self.leaf[t0:t1], -1))

    def forward(self, reflectance):
        """Per-pixel log-probabilities (B,C,H,W); four trees at a time to limit memory."""
        f = self.bn(torch.asinh(forest_features(reflectance.float())))
        p = sum(self._route(f, t, min(t + 4, self.T)) for t in range(0, self.T, 4)) / self.T
        return torch.log(p.clamp(min=1e-6))
