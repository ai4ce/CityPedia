"""Backbones: build the one that a `conf/backbone/*.yaml` node names by `_target_`."""

from __future__ import annotations

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from citypedia.backbones.base import Backbone


def build_backbone(backbone: DictConfig, device: str) -> Backbone:
    arguments = OmegaConf.to_container(backbone, resolve=True)
    return instantiate(arguments, device=device)
