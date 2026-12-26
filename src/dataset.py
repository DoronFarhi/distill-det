from pathlib import Path

import kagglehub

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
