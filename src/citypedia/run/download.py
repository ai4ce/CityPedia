"""Fetch the released SAE of the configured unit into the output layout.

    uv run python -m citypedia.run.download dataset=tsp6k

The files are checked against `checksums/checkpoints.sha256`. Only the units listed there
are released; every other unit is produced by `train`.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path

import hydra
from omegaconf import DictConfig

from citypedia.paths import CHECKSUMS_DIR, CONF_DIR, Paths
from citypedia.sae import CONFIG, WEIGHTS

log = logging.getLogger(__name__)
SUFFIXES = {WEIGHTS: ".safetensors", CONFIG: ".yaml"}


def asset_stem(paths: Paths) -> str:
    return f"citypedia-sae-{paths.dataset}-{paths.backbone}-{paths.unit}"


def released() -> dict[str, str]:
    """File name -> SHA-256 of every released file."""
    lines = (CHECKSUMS_DIR / "checkpoints.sha256").read_text().split("\n")[:-1]
    return dict(reversed(line.split("  ", 1)) for line in lines)


def fetch(url: str, target: Path, sha256: str) -> None:
    """Download one file and keep it only if its SHA-256 is the expected one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, open(partial, "wb") as stream:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            stream.write(block)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise ValueError(f"{url}: the file does not have the expected SHA-256")
    shutil.move(partial, target)


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    paths = Paths.from_config(cfg)
    if paths.checkpoint.is_file() and not cfg.force:
        return
    stem, sums = asset_stem(paths), released()
    if stem + SUFFIXES[WEIGHTS] not in sums:
        raise SystemExit(
            f"{paths.dataset} {paths.backbone} {paths.unit} is not a released checkpoint. "
            f"Train it:  python -m citypedia.run.train dataset={paths.dataset} "
            f"backbone={paths.backbone} sae={cfg.sae.name} sae.k={cfg.sae.k} seed={cfg.seed}"
        )
    if cfg.checkpoints_url is None:
        raise SystemExit("`checkpoints_url` is not set: the checkpoints have no address yet.")
    for name, suffix in SUFFIXES.items():
        url = f"{cfg.checkpoints_url.rstrip('/')}/{stem}{suffix}"
        fetch(url, paths.unit_dir / name, sums[stem + suffix])
    log.info("%s %s: checkpoint written to %s", paths.dataset, paths.unit, paths.unit_dir)


if __name__ == "__main__":
    main()
