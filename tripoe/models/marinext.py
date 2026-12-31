"""Stand-alone PyTorch port of MariNeXt (Kikaki et al., ISPRS JPRS 2024) without mmcv/mmseg.

Architecture = SegNeXt-tiny: MSCAN backbone + LightHamHead (NMF "Hamburger"), configured as in
marinext/configs/marinext.tiny.240x240.mados.py:
  in_chans=11, embed_dims=[32,64,160,256], mlp_ratios=[8,8,4,4], depths=[3,3,5,2], drop_path=0.1,
  head: in_index=[0,1,2,3] (all four stages, incl. the high-resolution first stage), channels=256,
  ham_channels=256, MD_R=16, GroupNorm(32), dropout 0.1, num_classes=15.
SyncBN is replaced by BatchNorm2d (the official wrapper calls revert_sync_batchnorm).
Parameter names mirror the mmcv modules so official checkpoints load with strict=True after the
same key mapping as the official evaluation script ('decoder' -> 'decode_head', drop proj1/proj2).
The output is at 1/4 resolution; upsample bilinearly to the input size (as the official code does).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- backbone (MSCAN)
class DropPath(nn.Module):
    def __init__(self, p=0.):
        super().__init__(); self.p = p

    def forward(self, x):
        if self.p == 0. or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class Mlp(nn.Module):
    def __init__(self, dim, hidden, drop=0.):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden, 1); self.dwconv = DWConv(hidden); self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1); self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class StemConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(cin, cout // 2, 3, 2, 1), nn.BatchNorm2d(cout // 2), nn.GELU(),
            nn.Conv2d(cout // 2, cout, 3, 2, 1), nn.BatchNorm2d(cout))

    def forward(self, x):
        x = self.proj(x); _, _, H, W = x.shape
        return x.flatten(2).transpose(1, 2), H, W


class AttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv2_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)
        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x
        a = self.conv0(x)
        a = a + self.conv0_2(self.conv0_1(a)) + self.conv1_2(self.conv1_1(a)) + self.conv2_2(self.conv2_1(a))
        return self.conv3(a) * u


class SpatialAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj_1 = nn.Conv2d(d, d, 1); self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(d); self.proj_2 = nn.Conv2d(d, d, 1)

    def forward(self, x):
        return self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x)))) + x


class Block(nn.Module):
    def __init__(self, dim, mlp_ratio, drop=0., drop_path=0.):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim); self.attn = SpatialAttention(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim); self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))
        return x.reshape(B, C, N).permute(0, 2, 1)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, cout, patch=3, stride=2):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, patch, stride, patch // 2); self.norm = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = self.norm(self.proj(x)); _, _, H, W = x.shape
        return x.flatten(2).transpose(1, 2), H, W


class MSCAN(nn.Module):
    def __init__(self, in_chans=11, embed_dims=(32, 64, 160, 256), mlp_ratios=(8, 8, 4, 4),
                 drop_rate=0., drop_path_rate=0.1, depths=(3, 3, 5, 2)):
        super().__init__()
        self.num_stages = 4
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            pe = StemConv(in_chans, embed_dims[0]) if i == 0 else OverlapPatchEmbed(embed_dims[i - 1], embed_dims[i])
            blk = nn.ModuleList([Block(embed_dims[i], mlp_ratios[i], drop_rate, dpr[cur + j]) for j in range(depths[i])])
            cur += depths[i]
            setattr(self, f'patch_embed{i + 1}', pe); setattr(self, f'block{i + 1}', blk)
            setattr(self, f'norm{i + 1}', nn.LayerNorm(embed_dims[i]))
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]; outs = []
        for i in range(1, 5):
            x, H, W = getattr(self, f'patch_embed{i}')(x)
            for blk in getattr(self, f'block{i}'):
                x = blk(x, H, W)
            x = getattr(self, f'norm{i}')(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


# ---------------------------------------------------------------- head (LightHamHead)
class ConvModule(nn.Module):
    """conv -> (GroupNorm 'gn') -> (ReLU 'activate'); bias only when there is no norm (mmcv bias='auto')."""

    def __init__(self, cin, cout, gn_groups=None, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=gn_groups is None)
        self.with_norm = gn_groups is not None
        if self.with_norm:
            self.gn = nn.GroupNorm(gn_groups, cout)
        self.activate = nn.ReLU(inplace=True) if act else None

    def forward(self, x):
        x = self.conv(x)
        if self.with_norm:
            x = self.gn(x)
        return self.activate(x) if self.activate is not None else x


class NMF2D(nn.Module):
    def __init__(self, R=16, S=1, train_steps=6, eval_steps=7):
        super().__init__(); self.R, self.S, self.train_steps, self.eval_steps = R, S, train_steps, eval_steps

    @staticmethod
    def _step(x, bases, coef):
        coef = coef * torch.bmm(x.transpose(1, 2), bases) / (coef.bmm(bases.transpose(1, 2).bmm(bases)) + 1e-6)
        bases = bases * torch.bmm(x, coef) / (bases.bmm(coef.transpose(1, 2).bmm(coef)) + 1e-6)
        return bases, coef

    def forward(self, x):
        B, C, H, W = x.shape
        D, N = C // self.S, H * W
        x = x.view(B * self.S, D, N)
        bases = F.normalize(torch.rand((B * self.S, D, self.R), device=x.device, dtype=x.dtype), dim=1)
        coef = F.softmax(torch.bmm(x.transpose(1, 2), bases), dim=-1)  # inv_t = 1 for NMF
        for _ in range(self.train_steps if self.training else self.eval_steps):
            bases, coef = self._step(x, bases, coef)
        coef = coef * torch.bmm(x.transpose(1, 2), bases) / (coef.bmm(bases.transpose(1, 2).bmm(bases)) + 1e-6)
        return torch.bmm(bases, coef.transpose(1, 2)).view(B, C, H, W)


class Hamburger(nn.Module):
    def __init__(self, ch=256, R=16, gn_groups=32):
        super().__init__()
        self.ham_in = ConvModule(ch, ch, None, act=False)
        self.ham = NMF2D(R=R)
        self.ham_out = ConvModule(ch, ch, gn_groups, act=False)

    def forward(self, x):
        enjoy = F.relu(self.ham_in(x), inplace=True)
        enjoy = self.ham_out(self.ham(enjoy))
        return F.relu(x + enjoy, inplace=True)


class LightHamHead(nn.Module):
    def __init__(self, in_channels=(32, 64, 160, 256), in_index=(0, 1, 2, 3), channels=256, ham_channels=256,
                 R=16, num_classes=15, gn_groups=32, dropout=0.1):
        super().__init__()
        self.in_index = list(in_index)
        self.squeeze = ConvModule(sum(in_channels), ham_channels, gn_groups)
        self.hamburger = Hamburger(ham_channels, R, gn_groups)
        self.align = ConvModule(ham_channels, channels, gn_groups)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, 0, 0.01); nn.init.zeros_(self.conv_seg.bias)

    def forward(self, feats):
        feats = [feats[i] for i in self.in_index]
        size = feats[0].shape[2:]
        x = torch.cat([F.interpolate(f, size=size, mode='bilinear', align_corners=False) for f in feats], 1)
        x = self.align(self.hamburger(self.squeeze(x)))
        if self.dropout is not None:
            x = self.dropout(x)
        return self.conv_seg(x)


class MariNeXt(nn.Module):
    def __init__(self, in_chans=11, num_classes=15):
        super().__init__()
        self.backbone = MSCAN(in_chans=in_chans)
        self.decode_head = LightHamHead(num_classes=num_classes)

    def forward(self, x, upsample=True):
        out = self.decode_head(self.backbone(x))
        return F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False) if upsample else out


def load_official_checkpoint(model, path, map_location='cpu'):
    """Same key mapping as the official evaluation.py; strict loading so any mismatch fails loudly."""
    sd = torch.load(path, map_location=map_location, weights_only=True)
    sd = {k.replace('decoder', 'decode_head'): v for k, v in sd.items() if 'proj1' not in k and 'proj2' not in k}
    model.load_state_dict(sd, strict=True)
    return model
