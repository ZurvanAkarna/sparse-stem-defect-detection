"""Read the verified original PNGs and FSHNet release. Cache only the required assets."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
TRAIN = (4, 7, 17, 27, 34, 39, 48, 58, 59, 60, 72, 75, 77, 89, 93)
VALID = (78, 86, 96)
REVISION = "53c30f8b9fa68c03ab08edf27ea8c1310b4ced8a"
HASHES = json.loads((ROOT / "checksums.json").read_text())


class FitError(ValueError):
    """A detector could not fit this measurement."""


def url(name):
    if name.startswith("FSHNet/"):
        path = name.split("/")[1]
        if path.endswith(".pkl"):
            path = (
                "model/STEM_Z_Prior_Init_Block_8_lr_0.0001_interpolate_True_loG/" + path
            )
        return f"https://raw.githubusercontent.com/icthrm/Sparse-Sampling-Reconstruction/{REVISION}/{path}"
    return (
        "https://huggingface.co/datasets/gary23ai/EMSeek/resolve/main/atomic_defects/WSe2/"
        + name
    )


def asset(name):
    expected = HASHES[name]
    path = ROOT / "cache" / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url(name), timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected asset digest: " + name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def png(folder, k):
    with Image.open(io.BytesIO(asset(f"{folder}/{k}.png"))) as im:
        return np.array(im.convert("L" if folder == "image" else "RGB"))


def image(k):
    return png("image", k).astype(float)


def references(rgb):
    points = []
    for ch in [2, 1]:
        h = (rgb[:, :, ch] > 200) & (rgb[:, :, 3 - ch] < 50) & (rgb[:, :, 0] < 50)
        lab, n = ndi.label(h)
        if n:
            points.extend(ndi.center_of_mass(h, lab, range(1, n + 1)))
    return np.array(points, float).reshape(-1, 2)[:, ::-1]


def labels(k):
    rgb = png("label", k)
    L = references(rgb)
    n = ndi.label((rgb[:, :, 2] > 200) & (rgb[:, :, 1] < 50) & (rgb[:, :, 0] < 50))[1]
    return L, np.where(np.arange(len(L)) < n, "dim", "empty")
