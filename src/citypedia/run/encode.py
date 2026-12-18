"""Encode the patch tokens of every role into sparse codes.

uv run python -m citypedia.run.encode dataset=tsp6k
"""

from __future__ import annotations

import logging

import hydra
import numpy as np
from omegaconf import DictConfig

from citypedia.paths import CONF_DIR, Paths
from citypedia.sae import load_sae
from citypedia.sae.encode import encode_tokens

log = logging.getLogger(__name__)


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    paths = Paths.from_config(cfg)
    sae = load_sae(paths.unit_dir)
    for role in ("R", "V", "E"):
        if paths.codes(role).is_file() and not cfg.force:
            continue
        tokens = np.load(paths.tokens(role), mmap_mode="r")
        indices, values = encode_tokens(sae, tokens, cfg.backbone.has_cls, cfg.device)
        paths.codes(role).parent.mkdir(parents=True, exist_ok=True)
        np.savez(paths.codes(role), indices=indices, values=values)
        log.info("%s %s: codes of %s written, %s", paths.dataset, paths.unit, role, indices.shape)


if __name__ == "__main__":
    main()
