from __future__ import annotations

from pathlib import Path

from citypedia.paths import Paths


def test_layout_follows_the_config(load_config):
    cfg = load_config("out_root=/out", "dataset=bdd100k", "sae=matryoshka", "sae.k=4", "seed=2")
    paths = Paths.from_config(cfg)
    unit = Path("/out/bdd100k/clip_vitl14/matryoshka-m16384-k4-s2")
    assert paths.split("V") == Path("/out/bdd100k/splits/V.txt")
    assert paths.order(41) == Path("/out/bdd100k/orders/41.txt")
    assert paths.targets("V") == Path("/out/bdd100k/targets/grid16/V.npz")
    assert paths.tokens("R") == Path("/out/bdd100k/clip_vitl14/tokens/R.npy")
    assert paths.checkpoint == unit / "sae.safetensors"
    assert paths.codes("E") == unit / "codes/E.npz"
    assert paths.head_file(43) == unit / "heads/b10/graph/order43.npz"
    assert paths.results == unit / "results/b10/graph.json"
    assert paths.baseline("best_atom") == unit / "results/b10/best_atom.json"
    assert paths.baseline("random") == Path("/out/bdd100k/baselines/random.json")


def test_out_root_defaults_to_a_relative_folder(load_config, monkeypatch):
    monkeypatch.delenv("CITYPEDIA_OUT", raising=False)
    assert Paths.from_config(load_config()).out_root == Path("outputs")
