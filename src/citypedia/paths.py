"""Every output location, derived from the config. No other module builds a path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

REPO = Path(__file__).resolve().parents[2]
CONF_DIR = REPO / "conf"
SPLITS_DIR = REPO / "splits"  # the image-id lists used for the paper
CHECKSUMS_DIR = REPO / "checksums"  # SHA-256 of the expected dataset files


def unit_name(cfg: DictConfig, seed: int) -> str:
    """Folder name of one trained SAE: family, dictionary size, k and training seed."""
    return f"{cfg.sae.name}-m{cfg.sae.dictionary_size}-k{cfg.sae.k}-s{seed}"


@dataclass(frozen=True)
class Paths:
    """Output layout of one (dataset, backbone, SAE unit, budget, head) choice."""

    out_root: Path
    dataset: str
    backbone: str
    grid: int
    unit: str
    seed: int
    budget: int
    head: str

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Paths:
        return cls(
            out_root=Path(cfg.out_root),
            dataset=cfg.dataset.name,
            backbone=cfg.backbone.name,
            grid=int(cfg.backbone.grid),
            unit=unit_name(cfg, cfg.seed),
            seed=int(cfg.seed),
            budget=int(cfg.budget),
            head=cfg.head.name,
        )

    # dataset level: independent of the backbone, except for the patch grid of the targets

    @property
    def dataset_dir(self) -> Path:
        return self.out_root / self.dataset

    def split(self, role: str) -> Path:
        """Image ids of a role: R (train), V (validation) or E (test)."""
        return self.dataset_dir / "splits" / f"{role}.txt"

    def order(self, order: int) -> Path:
        """Exemplar order of one draw; a budget B is its first B images."""
        return self.dataset_dir / "orders" / f"{order}.txt"

    def targets(self, role: str) -> Path:
        return self.dataset_dir / "targets" / f"grid{self.grid}" / f"{role}.npz"

    # backbone level

    @property
    def backbone_dir(self) -> Path:
        return self.dataset_dir / self.backbone

    def tokens(self, role: str) -> Path:
        return self.backbone_dir / "tokens" / f"{role}.npy"

    def embeddings(self, role: str) -> Path:
        """Output embeddings of the images of a role, for the image-level baselines."""
        return self.backbone_dir / "embeddings" / f"{role}.npy"

    @property
    def embedding_sae_dir(self) -> Path:
        """The SAE on output embeddings that the DN-CBM-style baseline trains."""
        return self.backbone_dir / f"dncbm-s{self.seed}"

    # SAE unit level

    @property
    def unit_dir(self) -> Path:
        return self.backbone_dir / self.unit

    @property
    def checkpoint(self) -> Path:
        return self.unit_dir / "sae.safetensors"

    @property
    def unit_config(self) -> Path:
        return self.unit_dir / "config.yaml"

    def codes(self, role: str) -> Path:
        return self.unit_dir / "codes" / f"{role}.npz"

    @property
    def graph(self) -> Path:
        return self.unit_dir / "graph.npz"

    # head level

    @property
    def head_dir(self) -> Path:
        return self.unit_dir / "heads" / f"b{self.budget}" / self.head

    def head_file(self, order: int) -> Path:
        return self.head_dir / f"order{order}.npz"

    @property
    def selection(self) -> Path:
        return self.head_dir / "selection.json"

    def baseline(self, name: str) -> Path:
        """Results of a baseline, at the level of the things it depends on."""
        folder = {
            "random": self.dataset_dir / "baselines",
            "gt_patch": self.dataset_dir / "baselines" / f"grid{self.grid}",
            "zero_shot": self.backbone_dir / "baselines",
            "dncbm": self.embedding_sae_dir / f"b{self.budget}",
            "best_atom": self.unit_dir / "results" / f"b{self.budget}",
            "argmax": self.unit_dir / "results" / f"b{self.budget}",
        }[name]
        return folder / f"{name}.json"

    @property
    def results(self) -> Path:
        return self.unit_dir / "results" / f"b{self.budget}" / f"{self.head}.json"
