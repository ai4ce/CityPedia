"""The prepare stage on a small synthetic dataset in the BDD100K layout."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from citypedia.data.datasets import DatasetSpec, Row, decode_label, discover
from citypedia.paths import Paths
from citypedia.run import prepare


@pytest.fixture
def dataset(tmp_path, load_config, monkeypatch):
    rng = np.random.default_rng(0)
    root = tmp_path / "data" / "bdd100k"
    for split, count in (("train", 40), ("val", 6)):
        (root / "images/10k" / split).mkdir(parents=True)
        (root / "labels/sem_seg/masks" / split).mkdir(parents=True)
        for i in range(count):
            name = f"{i // 2:08x}-{i:08x}" if split == "train" else f"ffff{i:04x}-{i:08x}"
            pixels = rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "images/10k" / split / f"{name}.jpg")
            label = rng.choice([0, 1, 13, 255], (24, 32)).astype(np.uint8)
            Image.fromarray(label).save(root / "labels/sem_seg/masks" / split / f"{name}.png")
    monkeypatch.setattr(prepare, "SPLITS_DIR", tmp_path / "splits")
    monkeypatch.setattr(prepare, "CHECKSUMS_DIR", tmp_path / "checksums")
    cfg = load_config(
        "dataset=bdd100k", f"data_root={tmp_path / 'data'}", f"out_root={tmp_path / 'out'}",
        "workers=1",
    )  # fmt: skip
    return cfg, root


def run(cfg, **changes):
    cfg = cfg.copy()
    cfg.update(changes)
    prepare.main.__wrapped__(cfg)
    return Paths.from_config(cfg)


def test_prepare_writes_roles_orders_and_targets(dataset):
    cfg, _ = dataset
    paths = run(cfg, record=True)
    ids = {role: paths.split(role).read_text().split() for role in "RVE"}
    assert (len(ids["R"]), len(ids["V"]), len(ids["E"])) == (36, 4, 6)
    assert sorted(paths.order(41).read_text().split()) == sorted(ids["R"])
    targets = np.load(paths.targets("V"))
    assert targets["q"].shape == (4, 19, 256) and targets["v"].shape == (4, 256)
    assert targets["class_pixels"].sum() == targets["valid_pixels"].sum()
    assert targets["presence"][:, [0, 1, 13]].all() and not targets["presence"][:, 2].any()


def test_a_second_run_checks_against_the_recorded_lists(dataset):
    cfg, root = dataset
    run(cfg, record=True)
    run(cfg, force=True)  # same files: passes
    victim = next((root / "images/10k/train").glob("*.jpg"))
    Image.new("RGB", (32, 24)).save(victim)
    with pytest.raises(ValueError, match="not the copy of the dataset"):
        run(cfg, force=True)


def test_a_changed_split_list_is_reported(dataset, tmp_path):
    cfg, _ = dataset
    run(cfg, record=True)
    listed = tmp_path / "splits/bdd100k/V.txt"
    listed.write_text("".join(reversed(listed.read_text().splitlines(keepends=True))))
    with pytest.raises(ValueError, match="differs from splits/bdd100k/V.txt"):
        run(cfg, force=True)


def test_cityscapes_layout_and_label_ids(tmp_path, load_config):
    spec = DatasetSpec.from_config(load_config("dataset=cityscapes").dataset)
    for folder, name in (("leftImg8bit", "aachen_000001_000019_leftImg8bit.png"),
                         ("gtFine", "aachen_000001_000019_gtFine_labelIds.png")):  # fmt: skip
        (tmp_path / folder / "train/aachen").mkdir(parents=True)
        Image.new("L", (4, 4)).save(tmp_path / folder / "train/aachen" / name)
    assert discover(spec, tmp_path, "train") == [
        Row(
            "aachen_000001_000019",
            "aachen_000001",
            "leftImg8bit/train/aachen/aachen_000001_000019_leftImg8bit.png",
            "gtFine/train/aachen/aachen_000001_000019_gtFine_labelIds.png",
        )
    ]
    decoded = decode_label(np.array([[7, 26, 0, 255, 33]], dtype=np.uint8), spec)
    assert decoded.tolist() == [[0, 13, -1, -1, 18]]
    with pytest.raises(ValueError, match="unknown label id"):
        decode_label(np.array([[40]], dtype=np.uint8), spec)
