from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from src.config import SAM3_PROMPTS, SAVED_SCORE

COLUMNS = ["image", "word", "label", "score", "x1", "y1", "x2", "y2"]


def find_boxes(teacher, path, prompts=SAM3_PROMPTS, half=False):
    """Run SAM3 on one image and return a list with one row per box."""
    image = Image.open(path).convert("RGB")
    result = teacher.detect(image, prompts, threshold=SAVED_SCORE, half=half)
    return [
        [Path(path).name, word, label, score, *box]
        for word, label, score, box in zip(
            result["words"], result["labels"], result["scores"], result["bboxes"]
        )
    ]


def label_images(teacher, paths, folder, prompts=SAM3_PROMPTS, half=False, size=50):
    """Label the images in parts, and save each part to its own file.

    If the run stops, call this function again: finished parts are skipped.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = []

    with tqdm(total=len(paths)) as progress:
        for start in range(0, len(paths), size):
            part = paths[start:start + size]
            file = folder / f"part_{start:05d}.csv"
            if not file.exists():
                rows = []
                for path in part:
                    rows += find_boxes(teacher, path, prompts, half)
                    progress.update()
                # Rename only after the file is complete, so a part is never half saved
                temporary = file.with_suffix(".tmp")
                pd.DataFrame(rows, columns=COLUMNS).to_csv(temporary, index=False)
                temporary.rename(file)
            else:
                progress.update(len(part))
            files.append(file)

    # A part without any box adds nothing to the table
    tables = [pd.read_csv(file) for file in files]
    return pd.concat([table for table in tables if len(table)], ignore_index=True)
