"""Fit the heads of one SAE unit on B exemplar images and select them on validation.

    uv run python -m citypedia.run.fit dataset=tsp6k head=graph budget=10

For each exemplar order and each rho of the head config, every class gets an L1 path. On the
validation split, each class picks one path point for grounding (by IoU) and one for
retrieval (by AP). The rho with the best validation value, averaged over the orders, is kept
per task. The test split is not read here.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import hydra
import numpy as np
from omegaconf import DictConfig
from scipy import sparse
from threadpoolctl import threadpool_limits

from citypedia import score
from citypedia.graph import AtomGraph, cooccurrence_graph
from citypedia.head import PathFit, choose_rho, design, fit_path, patch_codes, select_point
from citypedia.paths import CONF_DIR, Paths
from citypedia.run.common import load_codes, load_stacked, read_ids

log = logging.getLogger(__name__)
TASKS = ("grounding", "retrieval")
FIT_THREADS = 2
_STATE: dict = {}


@dataclass(frozen=True)
class Selected:
    """The selected head of every class for one task: weights (M + 1, C) with the bias last."""

    head: np.ndarray
    constant: np.ndarray  # (C,) value a class without a head predicts; NaN for a fitted head
    empty: np.ndarray  # (C,) bool: the class has no usable head and returns no image
    atoms: list[int]  # atoms used per class
    value: float  # validation value: macro IoU (grounding) or mAP (retrieval)
    resolved: bool  # every class had a converged path point


def head_matrix(fits: list[PathFit], picks: list[int]) -> tuple[np.ndarray, np.ndarray, list]:
    """(head (M + 1, C), constant (C,), atoms) of one path point per class.

    A pick beyond the end of a short path takes its last point; -1 predicts nothing.
    """
    dim = fits[0].weights.shape[1]
    head, constant, atoms = np.zeros((dim + 1, len(fits))), np.full(len(fits), np.nan), []
    for c, (fit, j) in enumerate(zip(fits, picks, strict=True)):
        if fit.constant is not None or j < 0:
            constant[c] = fit.constant if fit.constant is not None else 0.0
            atoms.append(0)
            continue
        j = min(j, len(fit.bias) - 1)
        head[:-1, c], head[-1, c] = fit.weights[j], fit.bias[j]
        atoms.append(int(fit.support[j]))
    return head, constant, atoms


def validate(head: np.ndarray, constant: np.ndarray, gallery: dict) -> tuple[np.ndarray, ...]:
    """Per-class IoU and AP (C,) of one head per class on a gallery."""
    probabilities = score.patch_probabilities(
        gallery["codes"], head[:-1], head[-1], constant, gallery["patches"]
    )
    counts = score.grounding_counts(
        probabilities >= score.THRESHOLD, gallery["class_pixels"], gallery["valid_pixels"]
    )
    scores = score.image_scores(probabilities, score.top_patches(gallery["patches"]))
    ap = score.class_ap(scores, gallery["presence"], gallery["ids"], constant == 0.0)
    return score.iou(counts), ap


def _pick(fit: PathFit, metric: np.ndarray, tolerance: float) -> int:
    if fit.constant is not None:
        return 0
    return select_point(fit, metric[: len(fit.bias)], tolerance)


def select(fits: list[PathFit], gallery: dict, tolerance: float) -> dict[str, Selected]:
    """Per class and task, the path point chosen on the validation gallery."""
    points = max(len(fit.bias) for fit in fits)
    metrics = [validate(*head_matrix(fits, [j] * len(fits))[:2], gallery) for j in range(points)]
    selected = {}
    for task, values in zip(TASKS, zip(*metrics, strict=True), strict=True):
        table = np.stack(values)  # (points, C)
        picks = [_pick(fit, table[:, c], tolerance) for c, fit in enumerate(fits)]
        head, constant, atoms = head_matrix(fits, picks)
        iou, ap = validate(head, constant, gallery)
        selected[task] = Selected(
            head, constant, constant == 0.0, atoms,
            score.macro(iou if task == "grounding" else ap), min(picks) >= 0,
        )  # fmt: skip
    return selected


def _fit_unit(unit: tuple[float, int]) -> dict[str, Selected]:
    """All class paths of one (rho, order), then their selection on validation."""
    rho, order = unit
    codes, q, v = _STATE["exemplars"][order]
    with threadpool_limits(limits=FIT_THREADS):
        fits = [
            fit_path(*design(codes, q[:, c], v), _STATE["graph"], rho, **_STATE["solver"])
            for c in range(q.shape[1])
        ]
        return select(fits, _STATE["gallery"], _STATE["tolerance"])


def load_gallery(paths: Paths, role: str, features: int, codes: bool = True) -> dict:
    """Stacked codes, pixel counts, class presence and image ids of one role."""
    targets = np.load(paths.targets(role))
    return {
        "codes": load_stacked(paths, role, features) if codes else None,
        "class_pixels": targets["class_pixels"],
        "valid_pixels": targets["valid_pixels"],
        "presence": targets["presence"],
        "ids": read_ids(paths.split(role)),
        "patches": paths.grid**2,
    }


def composite_pairs(cfg: DictConfig) -> list[tuple[int, int]]:
    """Class index pairs of the composite queries of the dataset."""
    classes = list(cfg.dataset.classes)
    return [(classes.index(a), classes.index(b)) for a, b in cfg.dataset.get("composite", [])]


def load_graph(cfg: DictConfig, paths: Paths, codes: sparse.csr_matrix) -> AtomGraph:
    if not paths.graph.is_file() or cfg.force:
        cooccurrence_graph(codes, cfg.head.kappa, cfg.head.node_floor).save(paths.graph)
    return AtomGraph.load(paths.graph)


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    paths = Paths.from_config(cfg)
    if paths.selection.is_file() and not cfg.force:
        return
    features = cfg.sae.dictionary_size
    indices, values = load_codes(paths, "R")
    targets = np.load(paths.targets("R"))
    row = {image_id: k for k, image_id in enumerate(read_ids(paths.split("R")))}
    exemplars = {}
    for order in cfg.orders:
        rows = [row[i] for i in read_ids(paths.order(order))[: cfg.budget]]
        codes = [patch_codes(indices[k], values[k], features) for k in rows]
        exemplars[order] = (codes, targets["q"][rows], targets["v"][rows])
    rhos = [float(rho) for rho in cfg.head.rho]
    graph = None
    if any(rhos):
        graph = load_graph(cfg, paths, load_stacked(paths, "R", features))
    head = cfg.head
    _STATE.update(
        exemplars=exemplars, graph=graph, tolerance=head.selection_tolerance,
        gallery=load_gallery(paths, "V", features),
        solver={"points": head.l1_points, "decades": head.l1_decades,
                "tolerance": head.tolerance, "max_iter": head.max_iter},
    )  # fmt: skip
    units = [(rho, order) for rho in rhos for order in cfg.orders]
    with ProcessPoolExecutor(min(cfg.workers, len(units))) as pool:
        results = dict(zip(units, pool.map(_fit_unit, units), strict=True))

    record: dict = {"budget": cfg.budget, "orders": list(cfg.orders), "tasks": {}}
    chosen = {}
    for task in TASKS:
        validation = {
            rho: [results[rho, order][task].value for order in cfg.orders]
            if all(results[rho, order][task].resolved for order in cfg.orders) else None
            for rho in rhos
        }  # fmt: skip
        rho = choose_rho(
            {r: None if v is None else float(np.mean(v)) for r, v in validation.items()}
        )
        if rho is None:
            raise RuntimeError(f"{task}: no rho has a converged head for every class")
        chosen[task] = rho
        record["tasks"][task] = {
            "rho": rho,
            "validation": {str(r): v for r, v in validation.items()},
            "atoms": {str(o): results[rho, o][task].atoms for o in cfg.orders},
        }
    for order in cfg.orders:
        picked = {task: results[chosen[task], order][task] for task in TASKS}
        paths.head_file(order).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            paths.head_file(order),
            **{f"{task}_{name}": getattr(picked[task], name)
               for task in TASKS for name in ("head", "constant", "empty")},
        )  # fmt: skip
    paths.selection.write_text(json.dumps(record, indent=2) + "\n")
    log.info("%s %s b%d %s: rho %s", paths.dataset, paths.unit, cfg.budget, paths.head, chosen)


if __name__ == "__main__":
    main()
