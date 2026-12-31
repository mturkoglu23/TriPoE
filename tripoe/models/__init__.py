import torch
from .early_fusion import EarlyFusion
from .marinext import MariNeXt
from .segformer import SegFormer, load_mit_pretrained
from .tripoe import TriPoE
from .unet import UNet


def build_model(cfg, in_ch, n_cls, pretrained=None):
    """cfg: dict of a configs/*.json file; pretrained: path of the ImageNet-pretrained MiT-B2 weights or None."""
    def segformer(channels):
        m = SegFormer(channels, n_cls, variant='b2', drop_path=0.1)
        return load_mit_pretrained(m, pretrained) if pretrained else m
    name = cfg['model']
    if name == 'tripoe':
        return TriPoE(segformer(in_ch), in_ch, n_cls, indices=cfg.get('indices', 16), forest=cfg.get('forest', True),
                      learn_forest_weight=cfg.get('learn_forest_weight', False))
    if name == 'segformer':
        return segformer(in_ch)
    if name == 'early_fusion':
        return EarlyFusion(segformer, in_ch)
    if name == 'marinext':
        return MariNeXt(in_ch, n_cls)
    if name == 'unet':
        return UNet(in_ch, n_cls, base=16)
    raise ValueError(name)


def load_checkpoint(model, path, device='cpu'):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    return model
