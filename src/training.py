import math
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.evaluation import evaluate
from src.model import freeze_batchnorm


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
    freeze_batchnorm(model)   # model.train() turned the BatchNorm layers on again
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

        history.append({
            "learning rate": optimizer.param_groups[0]["lr"],
            "loss": loss.item(),
            **{k: v.item() for k, v in losses.items()},
        })
    return history


@torch.no_grad()
def validation_loss(model, loader, device):
    """Return the average loss on images that the model does not learn from.

    Torchvision computes the losses only in training mode. We stay in this mode,
    but without gradients and without an optimizer, so no weight changes.
    """
    model.train()
    freeze_batchnorm(model)
    torch.manual_seed(0)   # The losses use a random sample of regions: always the same one
    total, count = 0, 0
    for images, targets in tqdm(loader, leave=False):
        images = [image.to(device) for image in images]
        targets = [
            {name: target[name].to(device) for name in ("boxes", "labels")} for target in targets
        ]
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = sum(model(images, targets).values())
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def load_checkpoint(folder, device):
    """Return the newest checkpoint that can be read, or None if there is none."""
    found = []
    for path in Path(folder).glob("checkpoint_*.pth"):
        try:
            found.append(torch.load(path, map_location=device))
        except Exception as error:   # Colab may have stopped in the middle of saving
            print(f"Skipping {path.name}, it cannot be read: {error}")
    return max(found, key=lambda checkpoint: len(checkpoint["history"]), default=None)


def fit(model, train_loader, val_loader, folder, device, epochs, learning_rate, drop_after):
    """Train for several epochs, and return two tables: one row per epoch, one row per update.

    After every epoch we save a checkpoint in `folder`. If the training stopped,
    run the same call again and it continues from the last epoch that was saved.
    The weights with the highest validation mAP are saved in best.pth.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    settings = {"epochs": epochs, "learning_rate": learning_rate, "drop_after": drop_after}
    optimizer = make_optimizer(model, learning_rate)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    history, updates = [], []

    checkpoint = load_checkpoint(folder, device)
    if checkpoint:
        if checkpoint["settings"] != settings:
            raise ValueError(f"{folder} has a run with other settings: {checkpoint['settings']}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history, updates = checkpoint["history"], checkpoint["updates"]
        print(f"Continuing after epoch {len(history)}")

    for epoch in range(len(history) + 1, epochs + 1):
        start = time.time()
        torch.manual_seed(epoch)   # The same order of images, also after a restart

        # The learning rate: full until `drop_after`, and then 10 times smaller
        rate = learning_rate if epoch <= drop_after else learning_rate / 10
        for group in optimizer.param_groups:
            group["lr"] = rate

        # 1. Train. In the first epoch the learning rate rises slowly
        warmup = len(train_loader) if epoch == 1 else 0
        losses = train_epoch(model, train_loader, optimizer, scaler, device, warmup)

        updates += [{"epoch": epoch, **update} for update in losses]

        # 2. Check on the validation images, without learning
        averages = pd.DataFrame(losses).drop(columns="learning rate").mean().to_dict()
        row = {
            "epoch": epoch,
            "learning rate": rate,
            **averages,
            "validation loss": validation_loss(model, val_loader, device),
            **evaluate(model, val_loader, device),
            "minutes": (time.time() - start) / 60,
        }
        history.append(row)
        print(
            f"Epoch {epoch}: loss {row['loss']:.3f}, validation loss {row['validation loss']:.3f}, "
            f"mAP {row['mAP']:.3f}, {row['minutes']:.1f} minutes"
        )

        # 3. Save. The best weights first, so that a checkpoint always has its best.pth
        if row["mAP"] == max(old["mAP"] for old in history):
            torch.save(model.state_dict(), folder / "best.pth")
        # Two files in turns: if the saving of one is cut, the other is still good
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "updates": updates,
                "settings": settings,
            },
            folder / f"checkpoint_{epoch % 2}.pth",
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        pd.DataFrame(updates).to_csv(folder / "updates.csv", index=False)

    return pd.DataFrame(history), pd.DataFrame(updates)
