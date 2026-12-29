import torch
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import batched_nms

from src.config import CLASSES

VERSIONS = {
    "v1": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    "v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
}

# COCO class name -> our class number (0 is the background)
COCO_TO_OURS = {
    "person": 1,
    "car": 2,
    "motorcycle": 2,
    "bus": 2,
    "truck": 2,
    "bicycle": 3,
}


def load_coco_model(version="v1", trainable_layers=3):
    """Load Faster R-CNN with all the weights that were trained on COCO."""
    build, weights = VERSIONS[version]
    return build(weights=weights, trainable_backbone_layers=trainable_layers)


def build_model(version="v1", trainable_layers=3):
    """Load the COCO model, and replace only the Predictor with a new one."""
    model = load_coco_model(version, trainable_layers)
    inputs = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(inputs, len(CLASSES) + 1)
    return model


def coco_to_ours(prediction, version="v1", max_iou=0.5):
    """Keep only our classes in a prediction of the original COCO model."""
    names = VERSIONS[version][1].meta["categories"]
    ours = torch.tensor([COCO_TO_OURS.get(name, 0) for name in names])
    labels = ours.to(prediction["labels"].device)[prediction["labels"]]

    keep = labels > 0
    boxes, scores, labels = prediction["boxes"][keep], prediction["scores"][keep], labels[keep]

    # A car and a truck are now the same class, so there can be new duplicates
    keep = batched_nms(boxes, scores, labels, max_iou)
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
