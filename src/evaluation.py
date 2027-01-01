import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou
from tqdm.auto import tqdm

from src.config import CLASSES


@torch.inference_mode()
def evaluate(model, loader, device, change=None):
    """Compare the predictions with the boxes of SAM3, and return the mAP.

    change: a function that changes each prediction, for the COCO model.
    """
    model.eval()
    metric = MeanAveragePrecision(class_metrics=True)
    for images, targets in tqdm(loader, leave=False):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            predictions = model([image.to(device) for image in images])
        if change:
            predictions = [change(prediction) for prediction in predictions]
        predictions = [{k: v.cpu() for k, v in p.items()} for p in predictions]
        metric.update(predictions, targets)

    values = metric.compute()
    result = {"mAP": values["map"].item(), "mAP50": values["map_50"].item()}
    # The metric returns the classes by number, and 0 is the background
    for number, value in zip(values["classes"].tolist(), values["map_per_class"].tolist()):
        result[CLASSES[number - 1]] = value
    return result


@torch.inference_mode()
def precision_recall(model, loader, device, score_limit=0.5):
    """Return the precision-recall curve of every class, with IoU of at least 0.5.

    The result of each class is (recall, precision, point). `point` is the place
    on the curve where we keep only boxes with a score of at least `score_limit`.
    """
    model.eval()
    metric = MeanAveragePrecision(iou_thresholds=[0.5], extended_summary=True)
    for images, targets in tqdm(loader, leave=False):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            predictions = model([image.to(device) for image in images])
        metric.update([{k: v.cpu() for k, v in p.items()} for p in predictions], targets)

    values = metric.compute()
    # Dimensions: IoU limit, recall, class, object size (0 = all), boxes per image (-1 = 100)
    precision = values["precision"][0, :, :, 0, -1]
    scores = values["scores"][0, :, :, 0, -1]
    recall = torch.linspace(0, 1, len(precision))

    curves = {}
    for column, number in enumerate(values["classes"].tolist()):
        sure = (scores[:, column] >= score_limit).nonzero().flatten()
        point = None
        if len(sure):
            point = (recall[sure[-1]].item(), precision[sure[-1], column].item())
        curves[CLASSES[number - 1]] = (recall.tolist(), precision[:, column].tolist(), point)
    return curves


def mark_correct(prediction, target, iou_limit=0.5):
    """Is each predicted box correct? Return a list of True and False.

    We start from the highest score. A box is correct if it has the same class
    and enough overlap with a real box that is still free. Each real box can be
    used once, so a duplicate is a mistake.
    """
    correct = [False] * len(prediction["boxes"])
    free = [True] * len(target["boxes"])
    overlap = box_iou(prediction["boxes"], target["boxes"])
    for i in prediction["scores"].argsort(descending=True).tolist():
        options = [
            j for j in range(len(free))
            if free[j] and target["labels"][j] == prediction["labels"][i] and overlap[i, j] >= iou_limit
        ]
        if options:
            best = max(options, key=lambda j: overlap[i, j])
            correct[i], free[best] = True, False
    return correct


@torch.inference_mode()
def score_limits(model, loader, device, limits):
    """Return the precision, recall and F1 of every class, for every score limit."""
    model.eval()
    rows, real = [], dict.fromkeys(CLASSES, 0)
    for images, targets in tqdm(loader, leave=False):
        for prediction, target in zip(model([image.to(device) for image in images]), targets):
            prediction = {name: value.cpu() for name, value in prediction.items()}
            correct = mark_correct(prediction, target)
            for number, score, right in zip(
                prediction["labels"].tolist(), prediction["scores"].tolist(), correct
            ):
                rows.append([CLASSES[number - 1], score, right])
            for number in target["labels"].tolist():
                real[CLASSES[number - 1]] += 1
    boxes = pd.DataFrame(rows, columns=["class", "score", "correct"])

    results = []
    for limit in limits:
        for name in CLASSES:
            kept = boxes[(boxes["class"] == name) & (boxes["score"] >= limit)]
            right = int(kept["correct"].sum())
            precision = right / len(kept) if len(kept) else 0.0
            recall = right / real[name] if real[name] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if right else 0.0
            results.append([limit, name, precision, recall, f1])
    return pd.DataFrame(results, columns=["limit", "class", "precision", "recall", "F1"])
