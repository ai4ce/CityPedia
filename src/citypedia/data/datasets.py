"""Dataset layouts: which files belong to a dataset, and how a label image is decoded."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf
from PIL import Image

IGNORE = -1
PARTS = ("train", "evaluation")  # the two official parts every dataset has

# Cityscapes labelIds -> the 19 evaluated trainIds (cityscapesScripts labels.py).
CITYSCAPES_LABEL_TO_TRAIN = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}  # fmt: skip


@dataclass(frozen=True)
class DatasetSpec:
    """One `conf/dataset/*.yaml` file."""

    name: str
    images: str  # glob under the dataset root; may hold {split}
    label: str  # label path template with {split}, {parent} (image folder) and {id}
    classes: tuple[str, ...]
    encoding: str  # `train_ids` or `cityscapes_label_ids`
    id_suffix: str = ""  # removed from the image stem to give the image id
    group: str | None = None  # regex with a `group` capture; None: each image is a group
    ignore_value: int | None = None
    splits: dict[str, str] | None = None  # part -> folder name, for {split}
    split_lists: dict[str, str] | None = None  # part -> file that lists its image stems
    composite: tuple[tuple[str, str], ...] = ()  # class pairs of the composite queries

    @classmethod
    def from_config(cls, cfg: DictConfig) -> DatasetSpec:
        values = OmegaConf.to_container(cfg, resolve=True)
        pairs = tuple(tuple(pair) for pair in values.get("composite", ()))
        spec = cls(**{**values, "classes": tuple(values["classes"]), "composite": pairs})
        if len(set(spec.classes)) != len(spec.classes):
            raise ValueError(f"{spec.name}: class names must be unique")
        if (spec.splits is None) == (spec.split_lists is None):
            raise ValueError(f"{spec.name}: give exactly one of `splits` and `split_lists`")
        return spec


@dataclass(frozen=True)
class Row:
    """One image with its label file; paths are relative to the dataset root."""

    image_id: str
    group: str
    image: str
    label: str
    sha256: str = ""  # of the image file


def discover(spec: DatasetSpec, root: Path, part: str) -> list[Row]:
    """The images of one official part with their labels, sorted by image path."""
    split = spec.splits[part] if spec.splits else ""
    images = sorted(root.glob(spec.images.format(split=split)))
    if spec.split_lists:
        listed = set((root / spec.split_lists[part]).read_text().split())
        by_stem = {image.stem: image for image in images}
        if missing := sorted(listed - set(by_stem)):
            raise FileNotFoundError(f"{spec.name}: {len(missing)} listed images are absent")
        images = sorted(by_stem[stem] for stem in listed)
    if not images:
        raise FileNotFoundError(f"{spec.name}: no {part} image under {root}")
    pattern = re.compile(spec.group) if spec.group else None
    rows = []
    for image in images:
        image_id = image.stem.removesuffix(spec.id_suffix)
        label = root / spec.label.format(split=split, parent=image.parent.name, id=image_id)
        if not label.is_file():
            raise FileNotFoundError(f"{spec.name}: label missing for {image_id}")
        match = pattern.match(image_id) if pattern else None
        if pattern and not match:
            raise ValueError(f"{spec.name}: image id without a group: {image_id}")
        rows.append(
            Row(
                image_id=image_id,
                group=match["group"] if match else image_id,
                image=image.relative_to(root).as_posix(),
                label=label.relative_to(root).as_posix(),
            )
        )
    if len({row.image_id for row in rows}) != len(rows):
        raise ValueError(f"{spec.name}: image ids are not unique in {part}")
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_label(raw: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Label image -> class index map with IGNORE; an unknown value is an error."""
    out = np.full(raw.shape, IGNORE, dtype=np.int16)
    values = set(np.unique(raw).tolist())
    if spec.encoding == "cityscapes_label_ids":
        # ids 0-33, and 255 for the licence plate (-1 stored as uint8)
        if not values <= set(range(34)) | {255}:
            raise ValueError("Cityscapes label image has an unknown label id")
        for label_id, train_id in CITYSCAPES_LABEL_TO_TRAIN.items():
            out[raw == label_id] = train_id
        return out
    if spec.encoding != "train_ids":
        raise ValueError(f"unsupported label encoding {spec.encoding}")
    if not values <= set(range(len(spec.classes))) | {spec.ignore_value}:
        raise ValueError("label image has values outside the class table")
    keep = raw != spec.ignore_value
    out[keep] = raw[keep]
    return out


def read_label(root: Path, row: Row, spec: DatasetSpec) -> np.ndarray:
    with Image.open(root / row.label) as image:
        return decode_label(np.asarray(image), spec)
