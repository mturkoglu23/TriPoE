# Third-party notices

The MIT licence of this repository covers the code of the authors. Some files follow or adapt the work of others; the
corresponding licence texts are in `licenses/`.

| File | Origin | Licence |
|---|---|---|
| `tripoe/models/marinext.py` | Stand-alone PyTorch port, without mmcv/mmsegmentation, of MariNeXt ([gkakogeorgiou/mados](https://github.com/gkakogeorgiou/mados)), which builds on [SegNeXt](https://github.com/Visual-Attention-Network/SegNeXt) (MSCAN backbone and LightHamHead) | MIT; Apache-2.0 |
| `tripoe/models/segformer.py` | SegFormer in plain PyTorch; module names and initialisation follow the implementation in [Hugging Face Transformers](https://github.com/huggingface/transformers); the input layer was changed to 11 bands | Apache-2.0 |
| copy-paste and flip/rotation augmentation, class weighting and test metrics (`train.py`, `tripoe/data.py`, `tripoe/losses.py`, `tripoe/metrics.py`) | Follow the official MADOS and MARIDA code | MIT |
| `lovasz_softmax` in `tripoe/losses.py` | Follows [bermanmaxim/LovaszSoftmax](https://github.com/bermanmaxim/LovaszSoftmax) | MIT |

Not included in this repository, and subject to their own terms: the MARIDA and MADOS data and the ImageNet-pretrained
MiT-B2 weights ([nvidia/mit-b2](https://huggingface.co/nvidia/mit-b2)).
