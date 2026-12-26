"""Human-drawn boxes from Flickr30k Entities. Used for checking only."""

import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from src.config import PERSON, VEHICLE_WORDS, VEHICLES

URL = (
    "https://raw.githubusercontent.com/BryanPlummer/"
    "flickr30k_entities/master/annotations.zip"
)

# Matches phrases such as: [/EN#12/people A young man]
PHRASE = re.compile(r"\[/EN#(\d+)/(\S+) ([^\]]+)\]")


def download_entities(folder="/content/entities"):
    """Download and unzip the annotations once. Return their folder."""
    folder = Path(folder)
    if not (folder / "Annotations").exists():
        folder.mkdir(parents=True, exist_ok=True)
        zip_path = folder / "annotations.zip"
        urllib.request.urlretrieve(URL, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(folder)
    return folder


def find_class(types, phrase):
    """Map a caption phrase to one of our classes, or None."""
    types = types.split("/")
    if "people" in types:
        return PERSON
    words = set(re.findall(r"[a-z]+", phrase.lower()))
    if "vehicles" in types and words & VEHICLE_WORDS:
        return VEHICLES
    return None


def load_human_boxes(folder, image_name):
    """Return {"bboxes": [[x1, y1, x2, y2], ...], "labels": [...]}."""
    stem = Path(image_name).stem
    sentences = (Path(folder) / "Sentences" / f"{stem}.txt").read_text("utf-8")

    # The captions link each object id to a phrase, and so to a class
    class_of_id = {}
    for object_id, types, phrase in PHRASE.findall(sentences):
        label = find_class(types, phrase)
        if label:
            class_of_id[object_id] = label

    # The XML file links the same ids to boxes
    result = {"bboxes": [], "labels": []}
    xml_path = Path(folder) / "Annotations" / f"{stem}.xml"
    for item in ET.parse(xml_path).getroot().findall("object"):
        box = item.find("bndbox")
        labels = {class_of_id.get(name.text) for name in item.findall("name")}
        labels.discard(None)
        if box is None or not labels:
            continue
        corners = [int(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        for label in sorted(labels):
            result["bboxes"].append(corners)
            result["labels"].append(label)
    return result
