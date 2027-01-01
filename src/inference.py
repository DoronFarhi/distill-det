import torch
from PIL import Image, ImageOps
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

from src.config import CLASSES
from src.visualize import draw_boxes

COLORS = {"Person": "red", "Motor vehicle": "lime", "Bicycle": "cyan"}
LONGEST_SIDE = 1333  # Torchvision never uses a longer side than this


def load_model(path, device):
    """Build Faster R-CNN v2, and load the weights that we trained."""
    # No COCO weights here: our file already has all the weights
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=len(CLASSES) + 1
    )
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def load_image(path):
    """Open an image in the correct direction, and make a very large one smaller."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
    return image


@torch.inference_mode()
def detect(model, image, score_limit=0.5):
    """Find the objects in one image. Return a list with one dictionary per object."""
    device = next(model.parameters()).device
    prediction = model([to_tensor(image).to(device)])[0]

    objects = []
    for box, number, score in zip(
        prediction["boxes"].tolist(), prediction["labels"].tolist(), prediction["scores"].tolist()
    ):
        if score >= score_limit:
            # Number 0 is the background, so our first class is number 1
            objects.append({"class": CLASSES[number - 1], "score": score, "box": box})
    return objects


def draw_objects(image, objects):
    """Draw the boxes of `detect`, with a different color for every class."""
    for name, color in COLORS.items():
        found = [item for item in objects if item["class"] == name]
        boxes = [item["box"] for item in found]
        scores = [f"{item['score']:.2f}" for item in found]
        image = draw_boxes(image, boxes, scores, color)
    return image
