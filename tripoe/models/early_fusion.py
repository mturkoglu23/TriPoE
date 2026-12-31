"""Early-fusion baseline: the inputs of the TriPoE experts are given to SegFormer as extra channels.
Input = [standardised bands ; BN(59 forest features) ; BN(16 normalised-difference indices)]."""
import torch
import torch.nn as nn
from .soft_forest import B, N_FEATURES, forest_features
from .tripoe import INIT_PAIRS


class EarlyFusion(nn.Module):
    def __init__(self, build_net, in_ch, indices=16, peak=4.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(in_ch)); self.register_buffer('std', torch.ones(in_ch))
        u = torch.zeros(indices, in_ch); v = torch.zeros(indices, in_ch)
        for k in range(indices):
            i, j = [B[n] for n in INIT_PAIRS[k]] if k < len(INIT_PAIRS) else (k % in_ch, (k + 3) % in_ch)
            u[k, i] = peak; v[k, j] = peak
        self.spec_u, self.spec_v = nn.Parameter(u), nn.Parameter(v)
        self.bn = nn.BatchNorm2d(N_FEATURES + indices)
        self.net = build_net(in_ch + N_FEATURES + indices)

    def set_stats(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean)); self.std.copy_(torch.as_tensor(std))

    def forward(self, x):
        with torch.autocast('cuda', enabled=False):
            raw = (x.float() * self.std.view(1, -1, 1, 1) + self.mean.view(1, -1, 1, 1)).clamp(min=0)
            f = torch.nan_to_num(torch.asinh(forest_features(raw)), nan=0.0, posinf=0.0, neginf=0.0)
            r = raw + 1e-4
            a = torch.einsum('kc,bchw->bkhw', torch.softmax(self.spec_u.float(), 1), r)
            b = torch.einsum('kc,bchw->bkhw', torch.softmax(self.spec_v.float(), 1), r)
            e = self.bn(torch.cat([f, (a - b) / (a + b)], 1))
        return self.net(torch.cat([x, e.to(x.dtype)], 1))
