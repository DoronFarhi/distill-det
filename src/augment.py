import torch
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import hflip


def flip(image, target):
    """Mirror the image and its boxes from left to right."""
    width = image.shape[2]
    x1, y1, x2, y2 = target["boxes"].unbind(1)
    # After the flip, the right side of the box becomes its left side
    boxes = torch.stack([width - x2, y1, width - x1, y2], dim=1)
    return hflip(image), {**target, "boxes": boxes}


def crop(image, target, left, top, width, height):
    """Cut a part of the image, and keep the objects whose center is inside it."""
    boxes = target["boxes"]
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    keep = (
        (center_x > left) & (center_x < left + width)
        & (center_y > top) & (center_y < top + height)
    )

    # Move the boxes to the new corner, and cut what is outside
    boxes = boxes[keep] - torch.tensor([left, top, left, top])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)

    image = image[:, top:top + height, left:left + width]
    return image, {**target, "boxes": boxes, "labels": target["labels"][keep]}


def random_crop(image, target, smallest):
    """Crop a random part, with sides of `smallest` to 1 times the image."""
    full_height, full_width = image.shape[1:]
    size = smallest + (1 - smallest) * torch.rand(1).item()
    height, width = int(full_height * size), int(full_width * size)
    top = torch.randint(full_height - height + 1, (1,)).item()
    left = torch.randint(full_width - width + 1, (1,)).item()

    new_image, new_target = crop(image, target, left, top, width, height)
    # If we lost all the objects, parts of them may still be visible. Keep the original
    if len(target["labels"]) and not len(new_target["labels"]):
        return image, target
    return new_image, new_target


class Augment:
    """Change a training image and its boxes in a random way."""

    def __init__(self, flip_chance=0.5, crop_chance=0.5, smallest_crop=0.6):
        self.flip_chance = flip_chance
        self.crop_chance = crop_chance
        self.smallest_crop = smallest_crop
        self.color = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)

    def __call__(self, image, target):
        image = self.color(image)
        if torch.rand(1).item() < self.crop_chance:
            image, target = random_crop(image, target, self.smallest_crop)
        if torch.rand(1).item() < self.flip_chance:
            image, target = flip(image, target)
        return image, target
