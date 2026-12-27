import re
from pathlib import Path

FLICKR_HANDLE = "hsankesara/flickr-image-dataset"


def download_flickr():
    """Download the Flickr dataset from Kaggle and return its folder."""
    import kagglehub

    # kagglehub keeps a local copy, so a second call does not download again
    return Path(kagglehub.dataset_download(FLICKR_HANDLE))


def list_images(root):
    """Return {image name: path}, with every image listed once."""
    paths = {}
    for path in sorted(Path(root).rglob("*.jpg")):
        # The same image may appear in more than one folder: keep one copy
        paths.setdefault(path.name, path)
    return paths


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


def split_words(caption):
    """Return the words of a caption in lowercase, without punctuation."""
    return re.findall(r"[a-z]+", caption.lower())


def count_votes(captions, words):
    """Return how many of the captions contain at least one of the words."""
    # Compare whole words, so "car" does not match "carpet"
    return sum(not words.isdisjoint(split_words(text)) for text in captions)
