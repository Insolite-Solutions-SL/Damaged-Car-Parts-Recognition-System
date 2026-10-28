"""Tiny synthetic YOLO datasets for the tests (no real data, no network)."""

import os

import numpy as np
import yaml
from PIL import Image, ImageOps

MIXED_LINES = ["0 0.634 0.46 0.723 0.92", "4 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4"]


def photo(seed, size=(160, 120)):
    """A smooth random texture; every seed is a visually different picture."""
    grid = (np.random.default_rng(seed).random((6, 8, 3)) * 255).astype("uint8")
    return Image.fromarray(grid).resize(size, Image.BICUBIC)


def variant(img, kind):
    """Cross-source style copies of a photo: stretched, mirrored or both."""
    if kind == "stretch":
        return img.resize((256, 256))
    if kind == "mirror":
        return ImageOps.mirror(img)
    if kind == "stretch+mirror":
        return ImageOps.mirror(img.resize((256, 256)))
    return img


def write_item(root, split, name, img, label_lines, with_label=True):
    """Write one image (+ label) into a standard ``split/images|labels`` YOLO tree."""
    img_dir = os.path.join(root, split, "images")
    lbl_dir = os.path.join(root, split, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    img.convert("RGB").save(os.path.join(img_dir, name), quality=92)
    if with_label:
        stem = os.path.splitext(name)[0]
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as fh:
            fh.write("\n".join(label_lines) + ("\n" if label_lines else ""))


def write_data_yaml(root, names):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "data.yaml"), "w") as fh:
        yaml.safe_dump({"names": list(names), "nc": len(names)}, fh)


def label_files(root):
    out = []
    for dirpath, _, files in os.walk(root):
        if os.path.basename(dirpath) == "labels":
            out += [os.path.join(dirpath, f) for f in files if f.endswith(".txt")]
    return sorted(out)


def read_rows(path):
    with open(path) as fh:
        return [line.split() for line in fh if line.strip()]
