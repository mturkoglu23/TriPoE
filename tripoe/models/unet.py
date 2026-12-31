"""Plain U-Net (4 down / 4 up), comparable to the MARIDA baseline U-Net (hidden_channels=16 by default)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_chans=11, num_classes=11, base=16):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 8]
        self.inc = _block(in_chans, ch[0])
        self.downs = nn.ModuleList([_block(ch[i], ch[i + 1]) for i in range(4)])
        self.ups = nn.ModuleList([_block(ch[4 - i] + ch[3 - i], ch[3 - i]) for i in range(4)])
        self.outc = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x, upsample=True):
        H, W = x.shape[-2:]
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2, ceil_mode=True)))
        y = skips.pop()
        for u in self.ups:
            s = skips.pop()
            y = F.interpolate(y, size=s.shape[-2:], mode='bilinear', align_corners=False)
            y = u(torch.cat([y, s], 1))
        return self.outc(y)
