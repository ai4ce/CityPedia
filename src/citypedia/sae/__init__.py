"""Sparse autoencoders: build one from the config, save it, load it."""

from __future__ import annotations

from pathlib import Path

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file, save_file

from citypedia.sae.base import BaseSAE

WEIGHTS, CONFIG = "sae.safetensors", "config.yaml"


def build_sae(sae: DictConfig | dict, input_dim: int, **recipe) -> BaseSAE:
    """The SAE that a `conf/sae/*.yaml` node names by `_target_`."""
    node = OmegaConf.to_container(sae, resolve=True) if isinstance(sae, DictConfig) else sae
    arguments = {key: value for key, value in node.items() if key != "name"}
    return instantiate(arguments, input_dim=input_dim, **recipe)


def save_sae(model: BaseSAE, directory: Path, sae: DictConfig | dict, **provenance) -> None:
    """Weights as safetensors, and the config that rebuilds the module."""
    directory.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, directory / WEIGHTS)
    node = OmegaConf.to_container(sae, resolve=True) if isinstance(sae, DictConfig) else sae
    record = {"sae": node, "input_dim": model.input_dim, **provenance}
    OmegaConf.save(OmegaConf.create(record), directory / CONFIG)


def load_sae(directory: Path) -> BaseSAE:
    record = OmegaConf.load(directory / CONFIG)
    model = build_sae(record.sae, record.input_dim)
    model.load_state_dict(load_file(directory / WEIGHTS))
    return model.eval()
