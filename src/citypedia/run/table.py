"""Print one table from the result files of `evaluate` and `baseline`.

    uv run python -m citypedia.run.table +experiment=table1

One row per method, four columns per dataset: IoU, pixel recall, mAP over the classes
(Single) and mAP over the composite queries (Composite). A cell is the mean over the seeds
of `table.seeds`; each seed value is already a mean over the exemplar orders. A cell whose
result file is missing is left empty.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import replace
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from citypedia.paths import CONF_DIR, Paths, unit_name

log = logging.getLogger(__name__)
METRICS = {"iou": "IoU", "recall": "Recall", "map": "Single", "composite": "Composite"}
LABELS = {
    "gt_patch": "GT at patch resolution",
    "random": "Random",
    "zero_shot": "Zero-shot",
    "dncbm": "DN-CBM-style",
    "best_atom": "PatchSAE, best atom",
    "argmax": "PatchSAE, argmax",
    "sparse": "Sparse head",
    "graph": "CityPedia",
}
HEADS = ("sparse", "graph")
SEEDLESS = ("gt_patch", "random", "zero_shot")


def result_file(paths: Paths, row: str) -> Path:
    return replace(paths, head=row).results if row in HEADS else paths.baseline(row)


def cell(files: list[Path], metric: str) -> float | None:
    """Mean of one metric over the result files of the seeds; None if any is missing."""
    values = []
    for file in files:
        if not file.is_file():
            return None
        record = json.loads(file.read_text())
        if metric not in record:
            return None
        values.append(record[metric]["mean"])
    return float(np.mean(values))


def collect(cfg: DictConfig) -> list[dict]:
    """One record per (row, dataset, metric) with a value or None."""
    base = Paths.from_config(cfg)
    records = []
    for row in cfg.table.rows:
        for dataset in cfg.table.datasets:
            seeds = cfg.table.seeds[:1] if row in SEEDLESS else cfg.table.seeds
            files = [
                result_file(
                    replace(base, dataset=dataset, unit=unit_name(cfg, seed), seed=seed), row
                )
                for seed in seeds
            ]
            for metric in METRICS:
                records.append({"row": row, "dataset": dataset, "metric": metric,
                                "value": cell(files, metric)})  # fmt: skip
    return records


def markdown(cfg: DictConfig, records: list[dict]) -> str:
    value = {(r["row"], r["dataset"], r["metric"]): r["value"] for r in records}
    datasets = list(cfg.table.datasets)
    header = ["Method"] + [f"{d} {name}" for d in datasets for name in METRICS.values()]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for row in cfg.table.rows:
        cells = [value[row, d, m] for d in datasets for m in METRICS]
        text = ["" if v is None else f"{v:.3f}" for v in cells]
        lines.append("| " + " | ".join([LABELS[row], *text]) + " |")
    return "\n".join(lines) + "\n"


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    records = collect(cfg)
    text = markdown(cfg, records)
    seeds = "-".join(str(s) for s in cfg.table.seeds)
    name = f"{cfg.backbone.name}-{cfg.sae.name}-k{cfg.sae.k}-b{cfg.budget}-seeds{seeds}"
    stem = Path(cfg.out_root) / "tables" / name
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(text)
    with open(stem.with_suffix(".csv"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["row", "dataset", "metric", "value"])
        writer.writeheader()
        writer.writerows(records)
    log.info("table written to %s\n%s", stem.with_suffix(".md"), text)


if __name__ == "__main__":
    main()
