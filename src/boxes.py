CORNERS = ["x1", "y1", "x2", "y2"]


def iou(box_a, box_b):
    """Return the overlap of two boxes, between 0 and 1."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Corners of the shared rectangle
    left = max(ax1, bx1)
    top = max(ay1, by1)
    right = min(ax2, bx2)
    bottom = min(ay2, by2)

    # A negative size means that the boxes do not touch, so we use 0
    width = max(0, right - left)
    height = max(0, bottom - top)
    shared = width * height

    # The shared area is inside both boxes, so we subtract it once
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return shared / (area_a + area_b - shared)


def remove_duplicates(table, max_iou):
    """Keep one box per object, inside each image and class."""
    kept_rows = []
    for _, group in table.groupby(["image", "label"]):
        # Start from the highest score
        group = group.sort_values("score", ascending=False)
        kept_boxes = []
        for index, box in zip(group.index, group[CORNERS].values.tolist()):
            # Keep the box only if it is different from all the boxes we kept
            if all(iou(box, other) <= max_iou for other in kept_boxes):
                kept_boxes.append(box)
                kept_rows.append(index)
    return table.loc[kept_rows]
