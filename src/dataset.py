import random
import re
from pathlib import Path

import kagglehub

from src.config import PERSON_WORDS, VEHICLE_WORDS

FLICKR_HANDLE = "hsankesara/flickr-image-dataset"


def download_flickr():
    """Download the Flickr dataset from Kaggle and return its folder."""
    # kagglehub keeps a local copy, so a second call does not download again
    return Path(kagglehub.dataset_download(FLICKR_HANDLE))


def list_images(root):
    """Return one path per image name, sorted by name."""
    unique = {}
    for path in Path(root).rglob("*.jpg"):
        # The same image may appear in more than one folder: keep one copy
        unique.setdefault(path.name, path)
    return [unique[name] for name in sorted(unique)]


def load_captions(root):
    """Return {image name: [caption, ...]} from the dataset's CSV file."""
    csv_path = next(Path(root).rglob("results.csv"))
    captions = {}
    with open(csv_path, encoding="utf-8") as file:
        next(file)  # Skip the header line
        for line in file:
            # Each line looks like: name.jpg| 0| A man is walking .
            parts = line.split("|")
            captions.setdefault(parts[0].strip(), []).append(parts[-1].strip())
    return captions


def mentions(captions, words):
    """Return True if any caption contains one of the words."""
    text = " ".join(captions).lower()
    # Compare whole words, so "car" does not match "carpet"
    return not words.isdisjoint(re.findall(r"[a-z]+", text))


def choose_test_images(captions, seed=42):
    """Choose 10 vehicle images, 10 person images and 5 random images."""
    rng = random.Random(seed)
    names = sorted(captions)
    vehicle = [n for n in names if mentions(captions[n], VEHICLE_WORDS)]
    vehicle_set = set(vehicle)
    person = [
        n for n in names
        if n not in vehicle_set and mentions(captions[n], PERSON_WORDS)
    ]

    chosen = {"vehicle": rng.sample(vehicle, 10), "person": rng.sample(person, 10)}
    used = set(chosen["vehicle"] + chosen["person"])
    chosen["random"] = rng.sample([n for n in names if n not in used], 5)
    return chosen
