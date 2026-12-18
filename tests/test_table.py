from __future__ import annotations

import json
from dataclasses import replace

from citypedia.paths import Paths, unit_name
from citypedia.run import table


def write(path, **metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({name: {"mean": value} for name, value in metrics.items()}))


def test_cells_are_means_over_seeds_and_missing_files_stay_empty(tmp_path, load_config):
    cfg = load_config(
        "+experiment=table1", f"out_root={tmp_path}", "table.datasets=[tsp6k]",
        "table.seeds=[0,1]", "table.rows=[random,argmax,graph]",
    )  # fmt: skip
    base = Paths.from_config(cfg)
    write(base.baseline("random"), map=0.8)
    for seed, iou in ((0, 0.2), (1, 0.4)):
        paths = replace(base, unit=unit_name(cfg, seed), head="graph")
        write(paths.results, iou=iou, map=0.9)
    write(base.baseline("argmax"), iou=0.1)  # seed 1 of this row is missing
    value = {(r["row"], r["metric"]): r["value"] for r in table.collect(cfg)}
    assert value["graph", "iou"] == 0.30000000000000004 and value["graph", "map"] == 0.9
    assert value["graph", "composite"] is None and value["argmax", "iou"] is None
    assert value["random", "map"] == 0.8
    text = table.markdown(cfg, table.collect(cfg))
    assert "| CityPedia | 0.300 |  | 0.900 |  |" in text


def test_the_table_preset_is_the_main_configuration(load_config):
    cfg = load_config("+experiment=table1")
    assert (cfg.backbone.name, cfg.sae.name, cfg.sae.k, cfg.budget) == (
        "clip_vitl14",
        "topk",
        32,
        10,
    )
    assert list(cfg.table.datasets) == ["tsp6k", "cityscapes", "bdd100k"]


def test_the_other_presets_fix_the_settings_of_their_tables(load_config):
    backbones = load_config("+experiment=backbones")
    assert (backbones.sae.k, backbones.budget, list(backbones.table.rows)) == (
        32, 30, ["graph", "zero_shot"],
    )  # fmt: skip
    families = load_config("+experiment=sae_families", "sae=matryoshka")
    assert (families.sae.k, families.budget, families.head.name) == (4, 30, "sparse")
    assert families.sae.name == "matryoshka"
