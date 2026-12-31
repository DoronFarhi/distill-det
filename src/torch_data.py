from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def to_corners(numbers, width, height):
    """Turn center x, center y, width, height (0 to 1) into corner pixels."""
    x, y, w, h = numbers
    return [
        (x - w / 2) * width,
        (y - h / 2) * height,
        (x + w / 2) * width,
        (y + h / 2) * height,
    ]


class DetectionDataset(Dataset):
    """Reads the images and boxes of one split: "train" or "val".

    change: a function that changes each image and its boxes, for augmentations.
    """

    def __init__(self, folder, split, change=None):
        self.change = change
        self.images = sorted((Path(folder) / "images" / split).glob("*.jpg"))
        self.labels = Path(folder) / "labels" / split

    def __len__(self):
        """How many images are there?"""
        return len(self.images)

    def __getitem__(self, index):
        """Return image number `index`, and its boxes and classes."""
        path = self.images[index]
        image = Image.open(path).convert("RGB")

        boxes, labels = [], []
        for line in (self.labels / f"{path.stem}.txt").read_text().splitlines():
            number, *position = line.split()
            boxes.append(to_corners(map(float, position), image.width, image.height))
            labels.append(int(number) + 1)  # In Torchvision, class 0 is the background

        target = {
            # reshape keeps the right shape (0, 4) for an image without boxes
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": index,
        }
        image = to_tensor(image)
        if self.change:
            image, target = self.change(image, target)
        return image, target


def collate(batch):
    """Keep the images as a list, because their sizes are different."""
    images, targets = zip(*batch)
    return list(images), list(targets)
