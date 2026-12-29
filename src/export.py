import shutil
from pathlib import Path

from PIL import Image

from src.boxes import CORNERS
from src.config import CLASSES


def to_yolo(box, width, height):
    """Turn corner pixels into center x, center y, width, height, from 0 to 1."""
    # SAM3 boxes can pass the border of the image by a few pixels
    x1, x2 = (min(max(value, 0), width) for value in (box[0], box[2]))
    y1, y2 = (min(max(value, 0), height) for value in (box[1], box[3]))
    return (
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def export_yolo(boxes, splits, paths, folder):
    """Save images and labels in the YOLO format.

    splits: {"train": [image names], "val": [image names]}
    """
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)  # Start clean, so old images do not stay
    by_image = dict(list(boxes.groupby("image")))

    for split, names in splits.items():
        image_dir = folder / "images" / split
        label_dir = folder / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for name in names:
            shutil.copy(paths[name], image_dir / name)
            with Image.open(paths[name]) as image:
                width, height = image.size

            lines = []
            if name in by_image:  # An empty image gets an empty label file
                rows = by_image[name]
                for label, box in zip(rows["label"], rows[CORNERS].values.tolist()):
                    numbers = " ".join(f"{v:.6f}" for v in to_yolo(box, width, height))
                    lines.append(f"{CLASSES.index(label)} {numbers}")
            (label_dir / name).with_suffix(".txt").write_text("\n".join(lines))

    # The settings file that tells YOLO where the data is
    names = "\n".join(f"  {number}: {label}" for number, label in enumerate(CLASSES))
    (folder / "data.yaml").write_text(
        f"path: {folder}\ntrain: images/train\nval: images/val\nnames:\n{names}\n"
    )
