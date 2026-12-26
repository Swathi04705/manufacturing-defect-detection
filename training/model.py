"""MobileNetV2 for transfer learning: which layers learn, the loss and the predictions."""
import torch
from torch import nn

import dataset  # noqa: F401  (makes the checks folder importable)
from checkpoint import normalise


def set_trainable(model, first_block=None):
    """Let the classification layer learn, plus the feature blocks from `first_block` on, if given."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    parts = [model.classifier] + ([] if first_block is None else [model.features[first_block:]])
    for part in parts:
        for parameter in part.parameters():
            parameter.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def training_mode(model):
    """Training mode with batch normalisation fixed to its ImageNet statistics.

    A batch of 8 holds about one defective image, which is too few to estimate new statistics.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def make_loss(labels, device):
    """Binary cross-entropy in which good and defective images count equally in total."""
    defective = labels.sum()
    weight = (len(labels) - defective) / defective
    return nn.BCEWithLogitsLoss(pos_weight=weight.to(device)), float(weight)


@torch.no_grad()
def predict_logits(model, images, device, batch_size):
    """Raw scores for a dataset without augmentation. The sigmoid of a score is P(defective)."""
    assert images.augment is None, "predictions must not use augmentation"
    model.eval()
    parts = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack(images.images[start:start + batch_size])
        parts.append(model(normalise(batch).to(device)).squeeze(1).cpu())
    return torch.cat(parts)
