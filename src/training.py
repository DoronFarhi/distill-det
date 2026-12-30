import math

import torch
from tqdm.auto import tqdm


def make_optimizer(model, learning_rate):
    """SGD with the settings that Torchvision used for Faster R-CNN."""
    weights = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(weights, lr=learning_rate, momentum=0.9, weight_decay=0.0001)


def train_epoch(model, loader, optimizer, scaler, device, warmup=0):
    """Train on all the images once, and return the losses of every update.

    warmup: raise the learning rate slowly in the first updates, because the
    new Predictor starts from random numbers.
    """
    model.train()
    full_rates = [group["lr"] for group in optimizer.param_groups]
    history = []

    for step, (images, targets) in enumerate(tqdm(loader, leave=False)):
        part = min(1, (step + 1) / warmup) if warmup else 1
        for group, rate in zip(optimizer.param_groups, full_rates):
            group["lr"] = rate * part

        images = [image.to(device) for image in images]
        targets = [
            {name: target[name].to(device) for name in ("boxes", "labels")} for target in targets
        ]

        # 1. Predict and compute the four losses, with 16-bit numbers on a GPU
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not math.isfinite(loss.item()):
            raise ValueError(f"The loss is {loss.item()}. Try a lower learning rate")

        # 2. Find the direction of the change, and 3. update the weights once
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        history.append({"loss": loss.item(), **{k: v.item() for k, v in losses.items()}})
    return history
