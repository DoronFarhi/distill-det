from PIL import ImageDraw, ImageFont

FONT_SIZE = 18


def draw_boxes(image, bboxes, labels, color="red"):
    """Return a copy of the image with boxes and labels drawn on it."""
    result = image.copy()  # Keep the original image unchanged
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=FONT_SIZE)

    for box, label in zip(bboxes, labels):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Place the label above the box, but never outside the image
        text_y = max(0, y1 - FONT_SIZE - 4)
        draw.text((x1, text_y), label, fill=color, font=font)

    return result