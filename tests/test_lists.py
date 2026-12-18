"""The lists shipped in `splits/` and `checksums/` are consistent with each other."""

from __future__ import annotations

import pytest

from citypedia.paths import CHECKSUMS_DIR, SPLITS_DIR

SIZES = {"tsp6k": (2699, 300, 1207), "cityscapes": (2677, 298, 500), "bdd100k": (6151, 849, 1000)}


def ids(dataset: str, name: str) -> list[str]:
    return (SPLITS_DIR / dataset / f"{name}.txt").read_text().split("\n")[:-1]


@pytest.mark.parametrize("dataset", SIZES)
def test_roles_are_disjoint_and_orders_cover_the_training_role(dataset):
    r, v, e = (ids(dataset, role) for role in "RVE")
    assert (len(r), len(v), len(e)) == SIZES[dataset]
    assert len(set(r) | set(v) | set(e)) == len(r) + len(v) + len(e)
    orders = [ids(dataset, f"order{o}") for o in (41, 42, 43)]
    assert all(sorted(order) == sorted(r) for order in orders)
    assert len({tuple(order[:10]) for order in orders}) == 3


@pytest.mark.parametrize("dataset", SIZES)
def test_every_listed_image_has_a_checksum(dataset):
    lines = (CHECKSUMS_DIR / f"{dataset}.sha256").read_text().split("\n")[:-1]
    files = [line.split("  ", 1)[1] for line in lines]
    assert all(len(line.split("  ", 1)[0]) == 64 for line in lines)
    assert len(files) == len(set(files)) and len(files) % 2 == 0  # an image and a label each
    listed = {i for role in "RVE" for i in ids(dataset, role)}
    text = "\n".join(files)
    assert all(i in text for i in listed)
    assert len(listed) <= len(files) // 2
