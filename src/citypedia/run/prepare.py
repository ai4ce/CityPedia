"""Check a downloaded dataset, then build its roles, exemplar orders and targets.

    uv run python -m citypedia.run.prepare dataset=tsp6k

The file hashes are compared with `checksums/`, and the computed roles and orders with the
lists in `splits/`, so a wrong copy of a dataset stops here.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from citypedia.data.datasets import PARTS, DatasetSpec, Row, discover, file_sha256, read_label
from citypedia.data.splits import assign_roles, exemplar_order
from citypedia.data.targets import class_presence, patch_targets, pixel_counts
from citypedia.paths import CHECKSUMS_DIR, CONF_DIR, SPLITS_DIR, Paths

log = logging.getLogger(__name__)
ROLES = ("R", "V", "E")


def _lines(path: Path) -> list[str]:
    return path.read_text().split("\n")[:-1]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))


def _hash(job: tuple[Path, str]) -> str:
    root, relative = job
    return file_sha256(root / relative)


def hash_files(root: Path, rows: list[Row], workers: int) -> dict[str, str]:
    """SHA-256 of every image and label file, by relative path."""
    files = sorted({path for row in rows for path in (row.image, row.label)})
    with ProcessPoolExecutor(workers) as pool:
        hashes = pool.map(_hash, [(root, f) for f in files], chunksize=32)
        return dict(zip(files, hashes, strict=True))


def check_checksums(name: str, hashes: dict[str, str], record: bool) -> None:
    """Compare the file hashes with `checksums/<name>.sha256` (the `sha256sum` format)."""
    path = CHECKSUMS_DIR / f"{name}.sha256"
    if record:
        _write_lines(path, [f"{digest}  {file}" for file, digest in hashes.items()])
        return
    if not path.is_file():
        log.warning("%s: no checksum list in the repository; files are not checked", name)
        return
    expected = dict(reversed(line.split("  ", 1)) for line in _lines(path))
    wrong = sorted(f for f in expected.keys() | hashes.keys() if expected.get(f) != hashes.get(f))
    if wrong:
        raise ValueError(
            f"{name}: {len(wrong)} files are missing, extra or differ from {path.name}, "
            f"for example {wrong[0]}. This is not the copy of the dataset the paper used."
        )


def check_lists(name: str, lists: dict[str, list[str]], record: bool) -> None:
    """Compare the computed roles and orders with the lists in `splits/<name>/`."""
    folder = SPLITS_DIR / name
    if record:
        for key, ids in lists.items():
            _write_lines(folder / f"{key}.txt", ids)
        return
    if not folder.is_dir():
        log.warning("%s: no split lists in the repository; roles are not checked", name)
        return
    for key, ids in lists.items():
        if _lines(folder / f"{key}.txt") != ids:
            raise ValueError(f"{name}: computed list {key} differs from splits/{name}/{key}.txt")


def build_roles(cfg: DictConfig, spec: DatasetSpec, root: Path, paths: Paths) -> dict:
    """Hash the files, assign the roles, check them and write the lists to the output root."""
    parts = {part: discover(spec, root, part) for part in PARTS}
    hashes = hash_files(root, [row for rows in parts.values() for row in rows], cfg.workers)
    check_checksums(spec.name, hashes, cfg.record)
    parts = {
        p: [replace(row, sha256=hashes[row.image]) for row in rows] for p, rows in parts.items()
    }
    roles = assign_roles(parts["train"], parts["evaluation"], seed=cfg.split_seed)
    lists = {role: [row.image_id for row in rows] for role, rows in roles.items()}
    lists |= {f"order{o}": exemplar_order(roles["R"], o) for o in cfg.orders}
    check_lists(spec.name, lists, cfg.record)
    for role in ROLES:
        _write_lines(paths.split(role), lists[role])
    for o in cfg.orders:
        _write_lines(paths.order(o), lists[f"order{o}"])
    log.info("%s: %s", spec.name, {role: len(rows) for role, rows in roles.items()})
    return roles


def load_roles(spec: DatasetSpec, root: Path, paths: Paths) -> dict[str, list[Row]]:
    """Roles from the lists that an earlier run wrote."""
    rows = {row.image_id: row for part in PARTS for row in discover(spec, root, part)}
    return {role: [rows[i] for i in _lines(paths.split(role))] for role in ROLES}


def _targets(job: tuple[Path, Row, DatasetSpec, tuple[int, int]]) -> tuple[np.ndarray, ...]:
    root, row, spec, grid = job
    label = read_label(root, row, spec)
    classes = len(spec.classes)
    q, v = patch_targets(label, classes, grid)
    class_pixels, valid_pixels = pixel_counts(label, classes, grid)
    return (
        q,
        v,
        class_pixels.astype(np.int32),
        valid_pixels.astype(np.int32),
        class_presence(label, classes),
    )


def write_targets(
    path: Path, root: Path, rows: list[Row], spec: DatasetSpec, grid: int, workers: int
) -> None:
    """One file per role, rows in role order: q, v, class_pixels, valid_pixels, presence."""
    jobs = [(root, row, spec, (grid, grid)) for row in rows]
    with ProcessPoolExecutor(workers) as pool:
        columns = zip(*pool.map(_targets, jobs, chunksize=8), strict=True)
    names = ("q", "v", "class_pixels", "valid_pixels", "presence")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{n: np.stack(c) for n, c in zip(names, columns, strict=True)})


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    spec = DatasetSpec.from_config(cfg.dataset)
    root = Path(cfg.data_root) / spec.name
    paths = Paths.from_config(cfg)
    if paths.split("E").is_file() and not (cfg.force or cfg.record):
        roles = load_roles(spec, root, paths)
    else:
        roles = build_roles(cfg, spec, root, paths)
    for role in ROLES:
        if paths.targets(role).is_file() and not cfg.force:
            continue
        write_targets(paths.targets(role), root, roles[role], spec, paths.grid, cfg.workers)
        log.info("%s: targets of %s written, %d images", spec.name, role, len(roles[role]))


if __name__ == "__main__":
    main()
