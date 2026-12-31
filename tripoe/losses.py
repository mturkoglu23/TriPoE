"""Class-weighted cross-entropy and Lovasz-softmax, both restricted to labelled pixels."""
import numpy as np
import torch
import torch.nn.functional as F
from .common import IGNORE


def class_weights(counts, c=1.03):
    """w_k = 1 / log(c + p_k), with p_k the share of class k among the labelled training pixels."""
    p = np.asarray(counts, np.float64) / np.sum(counts)
    return torch.tensor(1.0 / np.log(c + p), dtype=torch.float32)


def cross_entropy(logits, label, weight):
    valid = label != IGNORE
    if not valid.any():
        return logits.sum() * 0
    target = label.clamp(max=logits.shape[1] - 1)
    nll = -F.log_softmax(logits, 1).gather(1, target[:, None]).squeeze(1)
    w = weight[target] * valid
    return (w * nll).sum() / w.sum().clamp(min=1e-8)


def lovasz_softmax(logits, label):
    """Lovasz-softmax (Berman et al., CVPR 2018) averaged over the classes present in the batch."""
    v = label != IGNORE
    if not v.any():
        return logits.sum() * 0
    p = torch.softmax(logits.float(), 1).permute(0, 2, 3, 1)[v]
    y = label[v]
    losses = []
    for c in torch.unique(y):
        fg = (y == c).float()
        err, perm = torch.sort((fg - p[:, c]).abs(), descending=True)
        fg = fg[perm]
        total = fg.sum()
        jac = 1 - (total - fg.cumsum(0)) / (total + (1 - fg).cumsum(0))
        jac = torch.cat([jac[:1], jac[1:] - jac[:-1]])
        losses.append(torch.dot(err, jac))
    return torch.stack(losses).mean()
