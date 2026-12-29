import pandas as pd

from src.boxes import CORNERS, iou, remove_duplicates
from src.config import CLASSES, IOU_LIMIT, SCORE_LIMIT


def split_boxes(raw):
    """Return (kept, weak): the boxes we use, and the boxes below the score limit."""
    boxes = remove_duplicates(raw, IOU_LIMIT).copy()
    boxes["width"] = boxes["x2"] - boxes["x1"]
    boxes["height"] = boxes["y2"] - boxes["y1"]
    boxes["short_side"] = boxes[["width", "height"]].min(axis=1)

    is_kept = boxes["score"] >= SCORE_LIMIT
    return boxes[is_kept].copy(), boxes[~is_kept].copy()


def has_conflict(boxes, max_iou=0.7):
    """True if one object is marked both as a motor vehicle and as a bicycle."""
    vehicles = boxes[boxes["label"] == "Motor vehicle"][CORNERS].values
    bicycles = boxes[boxes["label"] == "Bicycle"][CORNERS].values
    return any(iou(a, b) > max_iou for a in vehicles for b in bicycles)


def describe_images(kept, weak, names):
    """Return a table with one row per image: boxes of each class, weak boxes, conflict."""
    table = pd.DataFrame(index=names)
    for label in CLASSES:
        table[label] = kept[kept["label"] == label]["image"].value_counts()
    table["boxes"] = kept["image"].value_counts()
    table["weak boxes"] = weak["image"].value_counts()
    table = table.reindex(names).fillna(0).astype(int)

    conflicts = [name for name, boxes in kept.groupby("image") if has_conflict(boxes)]
    table["conflict"] = table.index.isin(conflicts)
    return table
