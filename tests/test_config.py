from __future__ import annotations

import itertools

import pytest

from citypedia.paths import CONF_DIR

DIMS = {
    "clip_vitl14": (1024, 16, True),
    "siglip_so400m": (1152, 16, False),
    "pe_core_l14": (1024, 16, True),
    "qwen3_vl_emb_2b": (2048, 16, False),
}


def group(name: str) -> list[str]:
    return sorted(p.stem for p in (CONF_DIR / name).glob("*.yaml"))


def test_default_is_the_main_configuration(load_config):
    cfg = load_config()
    assert (cfg.dataset.name, cfg.backbone.name, cfg.sae.name) == ("tsp6k", "clip_vitl14", "topk")
    assert (cfg.sae.dictionary_size, cfg.sae.k, cfg.seed, cfg.budget) == (16384, 32, 0, 10)
    assert list(cfg.orders) == [41, 42, 43]
    assert (cfg.backbone.image_size, cfg.backbone.block, cfg.head.name) == (224, 22, "graph")
    assert dict(cfg.train) == {
        "passes": 10,
        "images_per_step": 16,
        "lr": 3.0e-4,
        "warmup_steps": 5,
        "gradient_clip_norm": 1.0,
        "aux_coefficient": 0.03125,
        "dead_threshold_steps": 5000,
    }


def test_every_file_is_named_after_its_name_key():
    assert set(group("backbone")) == set(DIMS)
    assert set(group("dataset")) == {"tsp6k", "cityscapes", "bdd100k"}
    assert set(group("sae")) == {"topk", "batchtopk", "matryoshka"}


@pytest.mark.parametrize(
    "choice",
    list(itertools.product(group("dataset"), group("backbone"), group("sae"), group("head"))),
)
def test_every_combination_composes(load_config, choice):
    dataset, backbone, sae, head = choice
    cfg = load_config(f"dataset={dataset}", f"backbone={backbone}", f"sae={sae}", f"head={head}")
    assert (cfg.dataset.name, cfg.backbone.name, cfg.sae.name, cfg.head.name) == choice
    assert (cfg.backbone.dim, cfg.backbone.grid, cfg.backbone.has_cls) == DIMS[backbone]
    assert len(cfg.backbone.revision) == 40
    assert cfg.backbone._target_.startswith("citypedia.backbones.")
    assert cfg.sae._target_.startswith(f"citypedia.sae.{sae}.")


def test_sparse_head_is_the_graph_head_without_the_graph_penalty(load_config):
    sparse, graph = load_config("head=sparse").head, load_config("head=graph").head
    assert list(sparse.rho) == [0.0] and list(graph.rho) == [0.1, 1.0, 10.0]
    assert {k: v for k, v in sparse.items() if k not in ("name", "rho")} == {
        k: v for k, v in graph.items() if k not in ("name", "rho")
    }


PRESETS = {
    "table1": {"budget": 10, "k": 32},
    "backbones": {"budget": 30, "k": 32},
    "sae_families": {"budget": 30, "k": 4},
}


def test_every_experiment_preset_composes(load_config):
    assert set(group("experiment")) == set(PRESETS)
    for name, expected in PRESETS.items():
        cfg = load_config(f"+experiment={name}")
        assert (cfg.budget, cfg.sae.k, cfg.sae.dictionary_size) == (
            expected["budget"],
            expected["k"],
            16384,
        )
