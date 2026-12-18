"""Score one baseline on the test split.

    uv run python -m citypedia.run.baseline dataset=tsp6k baseline=best_atom budget=10

`random` and `gt_patch` need the dataset only, `zero_shot` the output embeddings that
`extract` writes. `best_atom` needs the codes of an SAE unit.
`argmax` reads the sparse heads of the unit, so `fit head=sparse` runs first. `dncbm` trains
its own SAE on the output embeddings (once per seed) and probes it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from citypedia import baselines, score
from citypedia.backbones import build_backbone
from citypedia.head import PathFit, design, fit_path, patch_codes, select_point
from citypedia.paths import CONF_DIR, Paths
from citypedia.run.common import load_codes, read_ids
from citypedia.run.evaluate import _plain
from citypedia.run.fit import composite_pairs, load_gallery
from citypedia.sae import build_sae, load_sae, save_sae

log = logging.getLogger(__name__)


def grounding(decisions: np.ndarray, gallery: dict) -> dict:
    counts = score.grounding_counts(decisions, gallery["class_pixels"], gallery["valid_pixels"])
    class_iou, class_recall = score.iou(counts), score.recall(counts)
    return {"iou": score.macro(class_iou), "recall": score.macro(class_recall),
            "class_iou": class_iou, "class_recall": class_recall}  # fmt: skip


def retrieval(scores: np.ndarray, gallery: dict, empty: np.ndarray) -> dict:
    class_ap = score.class_ap(scores, gallery["presence"], gallery["ids"], empty)
    return {"map": score.macro(class_ap), "class_ap": class_ap}


def exemplars(cfg: DictConfig, paths: Paths, order: int) -> tuple[list, np.ndarray, np.ndarray]:
    """Patch codes and targets of the first `budget` images of one exemplar order."""
    indices, values = load_codes(paths, "R")
    targets = np.load(paths.targets("R"))
    row = {image_id: k for k, image_id in enumerate(read_ids(paths.split("R")))}
    rows = [row[i] for i in read_ids(paths.order(order))[: cfg.budget]]
    codes = [patch_codes(indices[k], values[k], cfg.sae.dictionary_size) for k in rows]
    return codes, targets["q"][rows], targets["v"][rows]


def composite(maps: np.ndarray, cfg: DictConfig, gallery: dict) -> dict:
    """Composite mAP of binary maps: the image score is the share of composed patches."""
    pairs = composite_pairs(cfg)
    if not pairs:
        return {}
    return {"composite": score.composite_map(maps.astype(float), pairs, gallery, pooled=False)}


def random(cfg: DictConfig, paths: Paths, gallery: dict) -> dict:
    class_ap = baselines.prevalence(gallery["presence"])
    out = {"map": score.macro(class_ap), "class_ap": class_ap}
    if pairs := composite_pairs(cfg):
        out["composite"] = score.composite_prevalence(pairs, gallery)
    return out


def gt_patch(cfg: DictConfig, paths: Paths, gallery: dict) -> dict:
    pixels = gallery["class_pixels"]
    masks = [
        baselines.best_patch_mask(pixels[:, c], gallery["valid_pixels"])
        for c in range(pixels.shape[1])
    ]
    return grounding(np.stack(masks), gallery)


def best_atom(cfg: DictConfig, paths: Paths, gallery: dict, order: int) -> dict:
    codes, q, v = exemplars(cfg, paths, order)
    atoms = []
    for c in range(q.shape[1]):
        x, y, w = design(codes, q[:, c], v)
        atoms.append(baselines.choose_atom(x, y, w) if len(y) else None)
    maps = baselines.atom_maps(gallery["codes"], atoms, gallery["patches"])
    thresholds = np.array([np.inf if a is None else a.threshold for a in atoms])
    scores = score.image_scores(maps, score.top_patches(gallery["patches"]))
    empty = np.array([a is None for a in atoms])
    masks = maps > thresholds[:, None, None]
    return (
        grounding(masks, gallery)
        | retrieval(scores, gallery, empty)
        | composite(masks, cfg, gallery)
        | {"atoms": [None if a is None else a.index for a in atoms]}
    )


def argmax(cfg: DictConfig, paths: Paths, gallery: dict, order: int) -> dict:
    heads = np.load(replace(paths, head="sparse").head_file(order))
    head, constant = heads["grounding_head"], heads["grounding_constant"]
    probabilities = score.patch_probabilities(
        gallery["codes"], head[:-1], head[-1], constant, gallery["patches"]
    )
    codes, q, v = exemplars(cfg, paths, order)
    mass = np.zeros((2, q.shape[1]))
    for c in range(q.shape[1]):
        _, y, w = design(codes, q[:, c], v)
        mass[:, c] = (w * y).sum(), (w * (1 - y)).sum()
    eligible = np.isnan(constant)
    masks = baselines.argmax_masks(probabilities, mass[0], mass[1], eligible)
    # image score: the share of patches given to the class
    return (
        grounding(masks, gallery)
        | retrieval(masks.mean(-1), gallery, ~eligible)
        | composite(masks, cfg, gallery)
    )


def zero_shot(cfg: DictConfig, paths: Paths, gallery: dict) -> dict:
    """Rank the images by the cosine of their output embedding with one text prompt."""
    backbone = build_backbone(cfg.backbone, "cpu")
    images = np.load(paths.embeddings("E"))
    classes = list(cfg.dataset.classes)
    texts = backbone.embed_texts([cfg.baseline.prompt.format(name=c) for c in classes]).numpy()
    out = retrieval((images @ texts.T).T, gallery, np.zeros(len(classes), bool))
    if pairs := composite_pairs(cfg):
        prompts = [cfg.baseline.composite_prompts[f"{a}-{b}"] for a, b in cfg.dataset.composite]
        scores = images @ backbone.embed_texts(prompts).numpy().T
        grid = paths.grid
        values = [
            score.average_precision(
                scores[:, k],
                score.adjacency_presence(
                    gallery["class_pixels"], gallery["valid_pixels"], a, b, grid
                ),
                gallery["ids"],
            )
            for k, (a, b) in enumerate(pairs)
        ]
        out["composite"] = score.macro(np.array(values))
    return out


def embedding_sae(cfg: DictConfig, paths: Paths):
    """The SAE on the output embeddings of the training images; trained once per seed."""
    folder = paths.embedding_sae_dir
    if not (folder / "config.yaml").is_file():
        torch.manual_seed(cfg.seed)
        embeddings = baselines.unit(np.load(paths.embeddings("R")))
        node = {"_target_": "citypedia.sae.topk.TopKSAE",
                "dictionary_size": cfg.baseline.dictionary_size, "k": cfg.baseline.k}  # fmt: skip
        # The released results drew the initial weights after those of a square model of
        # the input width. Build that model first, so that a seed gives the same SAE.
        build_sae(node | {"dictionary_size": embeddings.shape[1]}, embeddings.shape[1])
        sae = build_sae(
            node, input_dim=embeddings.shape[1], aux_coefficient=cfg.train.aux_coefficient,
            dead_threshold_steps=cfg.train.dead_threshold_steps,
        )  # fmt: skip
        baselines.train_embedding_sae(sae, embeddings, cfg.train, cfg.seed, cfg.device)
        save_sae(sae.cpu(), folder, node, dataset=paths.dataset, seed=int(cfg.seed))
    return load_sae(folder)


def _image_scores(fits: list[PathFit], picks: list[int], x) -> np.ndarray:
    """Image scores (C, N) of one path point per class; -1 gives NaN, a constant its value."""
    scores = np.full((len(fits), x.shape[0]), np.nan)
    for c, (fit, j) in enumerate(zip(fits, picks, strict=True)):
        if fit.constant is not None:
            scores[c] = fit.constant
        elif 0 <= j < len(fit.bias):
            scores[c] = baselines.head_scores(x, fit.weights[j], fit.bias[j])
    return scores


def dncbm(cfg: DictConfig, paths: Paths, gallery: dict, order: int) -> dict:
    """Image-level heads on the embedding SAE: fit on the exemplars, selected on validation."""
    sae = embedding_sae(cfg, paths)
    codes = {
        role: baselines.embedding_codes(sae, baselines.unit(np.load(paths.embeddings(role))))
        for role in ("R", "V", "E")
    }
    row = {image_id: k for k, image_id in enumerate(read_ids(paths.split("R")))}
    rows = [row[i] for i in read_ids(paths.order(order))[: cfg.budget]]
    labels = (np.load(paths.targets("R"))["presence"][rows] == 1).astype(np.float64)
    weights = np.full(len(rows), 1 / len(rows))
    solver = {"points": cfg.head.l1_points, "decades": cfg.head.l1_decades,
              "tolerance": cfg.head.tolerance, "max_iter": cfg.head.max_iter}  # fmt: skip
    x = codes["R"][rows]
    fits = [fit_path(x, labels[:, c], weights, **solver) for c in range(labels.shape[1])]
    validation = np.load(paths.targets("V"))["presence"]
    v_ids = read_ids(paths.split("V"))
    none = np.zeros(len(fits), bool)
    points = max(len(fit.bias) for fit in fits)
    table = np.stack([
        score.class_ap(_image_scores(fits, [j] * len(fits), codes["V"]), validation, v_ids, none)
        for j in range(points)
    ])  # fmt: skip
    tolerance = cfg.head.selection_tolerance
    picks = [
        0 if fit.constant is not None else select_point(fit, table[: len(fit.bias), c], tolerance)
        for c, fit in enumerate(fits)
    ]
    scores = _image_scores(fits, picks, codes["E"])
    out = retrieval(np.nan_to_num(scores), gallery, np.isnan(scores).all(1))
    if pairs := composite_pairs(cfg):
        values = [
            score.average_precision(
                np.minimum(scores[a], scores[b]),
                score.adjacency_presence(
                    gallery["class_pixels"], gallery["valid_pixels"], a, b, paths.grid
                ),
                gallery["ids"],
            )
            for a, b in pairs
        ]
        out["composite"] = score.macro(np.array(values))
    return out


ONCE = {"random": random, "gt_patch": gt_patch, "zero_shot": zero_shot}
PER_ORDER = {"best_atom": best_atom, "argmax": argmax, "dncbm": dncbm}


def _record(results: list[dict]) -> dict:
    """Means over the orders for the scalar metrics, per-order lists for the rest."""
    record: dict = {}
    for key, first in results[0].items():
        values = [r[key] for r in results]
        if isinstance(first, float):
            record[key] = {"mean": float(np.mean(values)), "per_order": values}
        else:
            record[key] = [_plain(v) if isinstance(v, np.ndarray) else v for v in values]
    return record


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    name = cfg.baseline.name
    paths = Paths.from_config(cfg)
    out = paths.baseline(name)
    if out.is_file() and not cfg.force:
        return
    with_codes = name in ("best_atom", "argmax")
    gallery = load_gallery(paths, "E", cfg.sae.dictionary_size, codes=with_codes)
    if name in ONCE:
        results = [ONCE[name](cfg, paths, gallery)]
    else:
        results = [PER_ORDER[name](cfg, paths, gallery, order) for order in cfg.orders]
    record = {"split": "test", "baseline": name, "images": len(gallery["ids"])} | _record(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    scalars = {k: round(v["mean"], 4) for k, v in record.items() if isinstance(v, dict)}
    log.info("%s %s: %s", paths.dataset, name, scalars)


if __name__ == "__main__":
    main()
