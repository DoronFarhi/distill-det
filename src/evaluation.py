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
