import torch
from torchmetrics.detection import MeanAveragePrecision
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
