# TriPoE

Code for **TriPoE**, a tri-expert product of experts for detecting floating marine debris in Sentinel-2 imagery.

Ceren Baş, Alper Talha Karadeniz, Muammer Türkoğlu
Department of Software Engineering, Samsun University, Samsun, Türkiye

TriPoE classifies every pixel with three experts and combines their evidence log-linearly:

1. a **spatial expert**, SegFormer-B2, which predicts at 1/4 resolution;
2. a **spectral expert** at 10 m resolution, with learnable normalised-difference indices initialised at known band pairs;
3. a **soft decision forest** over 59 spectral-textural features, fitted before the network is trained and then frozen.

## Results

Test split, mean ± standard deviation over five seeds, without test-time augmentation. The two datasets are used separately.

| Dataset | Model | mIoU | Marine Debris IoU |
|---|---|---|---|
| MARIDA | Random forest | 0.696 ± 0.004 | 0.692 ± 0.011 |
| | SegFormer-B2 | 0.770 ± 0.016 | 0.537 ± 0.050 |
| | TriPoE | 0.824 ± 0.011 | 0.703 ± 0.071 |
| MADOS | Random forest | 0.551 ± 0.002 | 0.552 ± 0.008 |
| | SegFormer-B2 | 0.790 ± 0.007 | 0.599 ± 0.019 |
| | TriPoE | 0.872 ± 0.018 | 0.804 ± 0.007 |

## Setup

```
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version (https://pytorch.org).

**Data.** Download [MARIDA](https://doi.org/10.5281/zenodo.5151941) and
[MADOS](https://doi.org/10.5281/zenodo.10664073) and unpack them so that these folders exist:

```
data/MARIDA/patches/  data/MARIDA/splits/
data/MADOS/Scene_0/ ...  data/MADOS/splits/
```

Other locations can be set with the environment variables `TRIPOE_RAW_MARIDA`, `TRIPOE_RAW_MADOS` and `TRIPOE_PREPARED`.
Then convert both datasets into memory-mapped arrays (about 4 GB each):

```
python prepare_marida.py
python prepare_mados.py
```

**Pretrained encoder.** Download `pytorch_model.bin` of [nvidia/mit-b2](https://huggingface.co/nvidia/mit-b2) to
`weights/mit_b2/`.

## Training and evaluation

```
python train.py --config configs/tripoe.json --dataset marida --seed 0 --pretrained weights/mit_b2/pytorch_model.bin
python evaluate.py --runs runs/marida_tripoe/seed0 --split val
python evaluate.py --runs runs/marida_tripoe/seed0 --split test
```

Training reads only the train and validation splits and keeps the averaged weights with the highest validation mIoU.
`--forest forests/marida/seed0.pt` loads the soft forest used in the experiments instead of fitting it again.
Small run-to-run differences are expected because some GPU operations are not deterministic.

| Config | Model | Seeds |
|---|---|---|
| `tripoe` | full model | 0-4 |
| `segformer` | SegFormer-B2 | 0-4 |
| `segformer_lovasz` | SegFormer-B2 with the Lovász term | 0-2 |
| `early_fusion` | features and indices as extra SegFormer input channels | 0-2 |
| `marinext`, `unet` | MariNeXt and U-Net (no pretrained weights) | 0-2 |
| `ablation_no_indices` | without the normalised-difference layer | 0-2 |
| `ablation_learned_forest_weight` | learned instead of fixed forest weight | 0-2 |
| `ablation_no_lovasz` | without the Lovász term | 0-2 |
| `ablation_no_aux` | without the auxiliary expert losses | 0-2 |
| `ablation_no_forest` | without the soft forest | 0-4 |

Random forest, and its post-hoc geometric fusion with SegFormer:

```
python random_forest.py --dataset marida --seed 0 --splits val test --save-probs
python evaluate.py --runs runs/marida_segformer/seed* --split test --rf-probs runs/marida_rf/seed0
```

Paired bootstrap intervals, single experts on validation, and inference time:

```
python bootstrap.py --a runs/marida_tripoe --b runs/marida_segformer --seeds 0 1 2 3 4 --split test --hierarchical
python expert_analysis.py --runs runs/marida_tripoe/seed*
python inference_time.py configs/segformer.json configs/tripoe.json
```

## Contents

```
configs/             run configurations with their seeds
forests/             fitted soft-forest parameters, per dataset and seed
tripoe/              datasets, losses, metrics and models
prepare_*.py         conversion of the raw datasets
train.py             training of all networks
evaluate.py          validation and test scores
random_forest.py     random-forest baseline
bootstrap.py         paired scene-level and hierarchical bootstrap
expert_analysis.py   single experts and share of unlabelled pixels per class
inference_time.py    parameters and inference time
```

## Licence

MIT, see `LICENSE`. Origins and licences of adapted parts are listed in `THIRD_PARTY_NOTICES.md`.
