"""SegFormer (Xie et al., NeurIPS 2021) in pure PyTorch, multispectral input.

Module/parameter names mirror HuggingFace `transformers` (SegformerModel / SegformerDecodeHead), so the
ImageNet-pretrained encoder `nvidia/mit-b{0..5}` loads with strict key matching (load_mit_pretrained).
The first patch embedding is adapted from RGB to C bands: pretrained R,G,B filters are copied to the
B4,B3,B2 positions, the remaining bands get the mean RGB filter, and all are scaled by 3/C.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MIT_CONFIGS = {  # hidden sizes, depths, heads, sr ratios, decoder hidden size
    'b0': ([32, 64, 160, 256], [2, 2, 2, 2], [1, 2, 5, 8], [8, 4, 2, 1], 256),
    'b1': ([64, 128, 320, 512], [2, 2, 2, 2], [1, 2, 5, 8], [8, 4, 2, 1], 256),
    'b2': ([64, 128, 320, 512], [3, 4, 6, 3], [1, 2, 5, 8], [8, 4, 2, 1], 768),
    'b3': ([64, 128, 320, 512], [3, 4, 18, 3], [1, 2, 5, 8], [8, 4, 2, 1], 768),
}
PATCH, STRIDE = [7, 3, 3, 3], [4, 2, 2, 2]


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__(); self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) >= self.p
        return x * keep / (1 - self.p)


class OverlapPatchEmbeddings(nn.Module):
    def __init__(self, k, s, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, k, s, k // 2)
        self.layer_norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.proj(x); H, W = x.shape[-2:]
        return self.layer_norm(x.flatten(2).transpose(1, 2)), H, W


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.query, self.key, self.value = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.sr_ratio = sr
        if sr > 1:
            self.sr = nn.Conv2d(dim, dim, sr, sr)
            self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.query(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        kv = x
        if self.sr_ratio > 1:
            kv = self.sr(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
            kv = self.layer_norm(kv)
        k = self.key(kv).view(B, -1, self.heads, self.hd).transpose(1, 2)
        v = self.value(kv).view(B, -1, self.heads, self.hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return o.transpose(1, 2).reshape(B, N, C)


class SelfOutput(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.dense(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.self = EfficientSelfAttention(dim, heads, sr)
        self.output = SelfOutput(dim)

    def forward(self, x, H, W):
        return self.output(self.self(x, H, W))


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        return self.dwconv(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.dense1, self.dwconv, self.dense2 = nn.Linear(dim, hidden), DWConv(hidden), nn.Linear(hidden, dim)

    def forward(self, x, H, W):
        return self.dense2(F.gelu(self.dwconv(self.dense1(x), H, W)))


class Layer(nn.Module):
    def __init__(self, dim, heads, sr, dp):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, sr)
        self.drop_path = DropPath(dp)
        self.layer_norm_2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim, dim * 4)

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attention(self.layer_norm_1(x), H, W))
        return x + self.drop_path(self.mlp(self.layer_norm_2(x), H, W))


class MiTEncoder(nn.Module):
    def __init__(self, in_chans, dims, depths, heads, srs, drop_path=0.1):
        super().__init__()
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.patch_embeddings = nn.ModuleList(
            OverlapPatchEmbeddings(PATCH[i], STRIDE[i], in_chans if i == 0 else dims[i - 1], dims[i]) for i in range(4))
        self.block, c = nn.ModuleList(), 0
        for i in range(4):
            self.block.append(nn.ModuleList(Layer(dims[i], heads[i], srs[i], dpr[c + j]) for j in range(depths[i])))
            c += depths[i]
        self.layer_norm = nn.ModuleList(nn.LayerNorm(d) for d in dims)

    def forward(self, x):
        feats = []
        for emb, blocks, norm in zip(self.patch_embeddings, self.block, self.layer_norm):
            x, H, W = emb(x)
            for blk in blocks:
                x = blk(x, H, W)
            x = norm(x).transpose(1, 2).reshape(x.shape[0], -1, H, W)
            feats.append(x)
        return feats


class SegformerBody(nn.Module):  # mirrors HF `SegformerModel` (attribute name `encoder`)
    def __init__(self, *args, **kw):
        super().__init__(); self.encoder = MiTEncoder(*args, **kw)

    def forward(self, x):
        return self.encoder(x)


class MLP(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.proj = nn.Linear(cin, cout)

    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2))


class DecodeHead(nn.Module):
    def __init__(self, dims, dh, n_cls, dropout=0.1):
        super().__init__()
        self.linear_c = nn.ModuleList(MLP(d, dh) for d in dims)
        self.linear_fuse = nn.Conv2d(4 * dh, dh, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(dh)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Conv2d(dh, n_cls, 1)

    def forward(self, feats):
        H, W = feats[0].shape[-2:]
        outs = []
        for f, mlp in zip(feats, self.linear_c):
            y = mlp(f).transpose(1, 2).reshape(f.shape[0], -1, *f.shape[-2:])
            outs.append(F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False))
        y = self.linear_fuse(torch.cat(outs[::-1], 1))
        return self.classifier(self.dropout(self.activation(self.batch_norm(y))))


class SegFormer(nn.Module):
    def __init__(self, in_chans=11, num_classes=15, variant='b2', drop_path=0.1):
        super().__init__()
        dims, depths, heads, srs, dh = MIT_CONFIGS[variant]
        self.segformer = SegformerBody(in_chans, dims, depths, heads, srs, drop_path)
        self.decode_head = DecodeHead(dims, dh, num_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):  # HF SegFormer initialisation
        if isinstance(m, (nn.Linear, nn.Conv2d)):  # HF: normal(0, initializer_range=0.02)
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, upsample=True):
        y = self.decode_head(self.segformer(x))
        return F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False) if upsample else y


def load_mit_pretrained(model, path, rgb_idx=(3, 2, 1)):
    """Load an HF `nvidia/mit-b*` checkpoint (.safetensors or .bin) into model.segformer.encoder (strict).
    rgb_idx: input-band positions of R, G, B (stack order B1..B12 without B9/B10 -> B4=3, B3=2, B2=1)."""
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location='cpu', weights_only=True)
    sd = {k[len('segformer.encoder.'):]: v for k, v in sd.items() if k.startswith('segformer.encoder.')}
    enc = model.segformer.encoder
    k0 = 'patch_embeddings.0.proj.weight'
    w = sd[k0]; C = enc.patch_embeddings[0].proj.in_channels
    if w.shape[1] != C:
        new = w.mean(1, keepdim=True).repeat(1, C, 1, 1)
        for j, b in enumerate(rgb_idx):
            new[:, b] = w[:, j]
        sd[k0] = new * (3.0 / C)
    enc.load_state_dict(sd, strict=True)
    return model
