"""Train the SAE of one unit on the training tokens of a backbone.

    uv run python -m citypedia.run.train dataset=tsp6k sae=topk sae.k=32 seed=0

Writes `sae.safetensors` and `config.yaml` into the unit folder. A BatchTopK or Matryoshka
SAE also gets its inference threshold, calibrated on training patches. Needs a GPU.
"""

from __future__ import annotations

import logging

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from citypedia.paths import CONF_DIR, Paths
from citypedia.sae import build_sae, save_sae
from citypedia.sae.batchtopk import BatchTopKSAE
from citypedia.sae.encode import calibrate
from citypedia.sae.train import train_sae

log = logging.getLogger(__name__)


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    paths = Paths.from_config(cfg)
    if paths.checkpoint.is_file() and not cfg.force:
        return
    tokens = np.load(paths.tokens("R"), mmap_mode="r")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    sae = build_sae(
        cfg.sae, input_dim=cfg.backbone.dim, aux_coefficient=cfg.train.aux_coefficient,
        dead_threshold_steps=cfg.train.dead_threshold_steps,
    )  # fmt: skip
    losses = train_sae(sae, tokens, cfg.backbone.has_cls, cfg.train, cfg.seed, cfg.device)
    if isinstance(sae, BatchTopKSAE):
        # on the CPU, where the threshold is bit-reproducible
        active = calibrate(sae.cpu(), tokens, "cpu")
        log.info("inference threshold %.6g, %d active atoms on the calibration patches",
                 float(sae.threshold), active)  # fmt: skip
    backbone = {key: cfg.backbone[key] for key in ("name", "repository", "revision", "block")}
    save_sae(
        sae.cpu(), paths.unit_dir, cfg.sae, dataset=paths.dataset, seed=int(cfg.seed),
        train=cfg.train, backbone=backbone, pass_losses=losses,
    )  # fmt: skip
    log.info("%s %s: SAE written to %s", paths.dataset, paths.unit, paths.unit_dir)


if __name__ == "__main__":
    main()
