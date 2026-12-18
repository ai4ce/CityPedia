"""Score the selected heads on the test split.

    uv run python -m citypedia.run.evaluate dataset=tsp6k head=graph budget=10

Writes macro IoU and pixel recall (grounding head), mAP over the classes and mAP over the
composite queries "a next to b" (retrieval head) for each exemplar order, with their means
over the orders. This stage and `baseline` are the only ones that read the test split.
"""

from __future__ import annotations

import json
import logging

import hydra
import numpy as np
from omegaconf import DictConfig

from citypedia import score
from citypedia.paths import CONF_DIR, Paths
from citypedia.run.fit import composite_pairs, load_gallery

log = logging.getLogger(__name__)


def evaluate_order(heads, gallery: dict, pairs: list[tuple[int, int]]) -> dict:
    """Test metrics of the two selected heads of one exemplar order."""
    out = {}
    for task in ("grounding", "retrieval"):
        head, constant = heads[f"{task}_head"], heads[f"{task}_constant"]
        probabilities = score.patch_probabilities(
            gallery["codes"], head[:-1], head[-1], constant, gallery["patches"]
        )
        if task == "grounding":
            counts = score.grounding_counts(
                probabilities >= score.THRESHOLD, gallery["class_pixels"], gallery["valid_pixels"]
            )
            out["class_iou"], out["class_recall"] = score.iou(counts), score.recall(counts)
            out["iou"], out["recall"] = (
                score.macro(out["class_iou"]),
                score.macro(out["class_recall"]),
            )
        else:
            scores = score.image_scores(probabilities, score.top_patches(gallery["patches"]))
            out["class_ap"] = score.class_ap(
                scores, gallery["presence"], gallery["ids"], heads[f"{task}_empty"]
            )
            out["map"] = score.macro(out["class_ap"])
            if pairs:
                out["composite"] = score.composite_map(probabilities, pairs, gallery, pooled=True)
    return out


def _plain(values: np.ndarray) -> list:
    return [None if np.isnan(x) else float(x) for x in values]


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    paths = Paths.from_config(cfg)
    if paths.results.is_file() and not cfg.force:
        return
    gallery = load_gallery(paths, "E", cfg.sae.dictionary_size)
    pairs = composite_pairs(cfg)
    per_order = [evaluate_order(np.load(paths.head_file(o)), gallery, pairs) for o in cfg.orders]
    record: dict = {"split": "test", "images": len(gallery["ids"]), "orders": list(cfg.orders)}
    for metric in ("iou", "recall", "map", "composite")[: 4 if pairs else 3]:
        values = [float(r[metric]) for r in per_order]
        record[metric] = {"mean": float(np.mean(values)), "per_order": values}
    for metric in ("class_iou", "class_recall", "class_ap"):
        record[metric] = [_plain(r[metric]) for r in per_order]
    paths.results.parent.mkdir(parents=True, exist_ok=True)
    paths.results.write_text(json.dumps(record, indent=2) + "\n")
    log.info(
        "%s %s b%d %s: IoU %.4f, recall %.4f, mAP %.4f", paths.dataset, paths.unit, cfg.budget,
        paths.head, *(record[m]["mean"] for m in ("iou", "recall", "map")),
    )  # fmt: skip


if __name__ == "__main__":
    main()
