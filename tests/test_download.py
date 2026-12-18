from __future__ import annotations

import hashlib

import pytest

from citypedia.paths import Paths
from citypedia.run import download


def test_released_units_are_the_three_seed_zero_clip_saes():
    names = sorted(download.released())
    assert len(names) == 6 and all(len(v) == 64 for v in download.released().values())
    assert names[0] == "citypedia-sae-bdd100k-clip_vitl14-topk-m16384-k32-s0.safetensors"


def test_asset_name_follows_the_unit(load_config):
    paths = Paths.from_config(load_config("dataset=cityscapes"))
    assert download.asset_stem(paths) == "citypedia-sae-cityscapes-clip_vitl14-topk-m16384-k32-s0"


def test_a_file_with_a_wrong_checksum_is_not_kept(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    download.fetch(source.as_uri(), tmp_path / "out/a.bin", good)
    assert (tmp_path / "out/a.bin").read_bytes() == b"weights"
    with pytest.raises(ValueError, match="expected SHA-256"):
        download.fetch(source.as_uri(), tmp_path / "out/b.bin", "0" * 64)
    assert not list((tmp_path / "out").glob("b.bin*"))


def test_an_unreleased_unit_names_the_train_command(load_config, tmp_path):
    cfg = load_config("seed=1", f"out_root={tmp_path}")
    with pytest.raises(SystemExit, match="not a released checkpoint. Train it"):
        download.main.__wrapped__(cfg)
    with pytest.raises(SystemExit, match="no address yet"):
        download.main.__wrapped__(load_config(f"out_root={tmp_path}", "checkpoints_url=null"))
