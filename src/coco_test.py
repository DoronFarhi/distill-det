"""A test set from COCO val2017: new images, with boxes that people made."""

import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from src.config import CLASSES
from src.model import COCO_TO_OURS

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_FILE = "annotations/instances_val2017.json"


def download(url, path):
    """Download one file, and save it only if the download was completed."""
    if not path.exists():
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as result:
            shutil.copyfileobj(source, result)
        part.rename(path)


def read_annotations(folder):
    """Download the annotations of COCO, and return those of val2017."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "annotations.zip"
    download(ANNOTATIONS_URL, archive)
    with zipfile.ZipFile(archive) as files:
        return json.loads(files.read(ANNOTATIONS_FILE))


def choose_images(data, per_class, seed=0):
    """Choose random images of every class. Return {image: its boxes and classes}."""
    names = {category["id"]: category["name"] for category in data["categories"]}
    boxes, crowded = {}, set()
    for item in data["annotations"]:
        number = COCO_TO_OURS.get(names[item["category_id"]])
        if number is None:
            continue
        if item["iscrowd"]:   # One box around many objects: we cannot count them
            crowded.add(item["image_id"])
            continue
        x, y, width, height = item["bbox"]
        if width > 0 and height > 0:
            boxes.setdefault(item["image_id"], []).append((number, [x, y, x + width, y + height]))

    chosen = set()
    for number in range(1, len(CLASSES) + 1):
        options = sorted(
            image for image, found in boxes.items()
            if image not in crowded and any(label == number for label, _ in found)
        )
        chosen.update(random.Random(seed).sample(options, min(per_class, len(options))))
    return {image: boxes[image] for image in sorted(chosen)}


class CocoTest(Dataset):
    """Downloads the chosen images, and reads them like `DetectionDataset`."""

    def __init__(self, folder, per_class=150):
        data = read_annotations(folder)
        chosen = choose_images(data, per_class)
        addresses = {image["id"]: image["coco_url"] for image in data["images"]}

        self.folder = Path(folder) / "images"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.targets = list(chosen.values())
        self.images = [self.folder / Path(addresses[image]).name for image in chosen]
        with ThreadPoolExecutor(16) as workers:
            list(workers.map(download, [addresses[image] for image in chosen], self.images))

    def __len__(self):
        """How many images are there?"""
        return len(self.images)

    def __getitem__(self, index):
        """Return image number `index`, and its boxes and classes."""
        image = to_tensor(Image.open(self.images[index]).convert("RGB"))
        labels, boxes = zip(*self.targets[index])
        return image, {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
