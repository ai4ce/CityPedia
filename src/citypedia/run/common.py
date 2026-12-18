"""File reading shared by the stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from citypedia.head import stack_codes
from citypedia.paths import Paths


def read_ids(path: Path) -> list[str]:
    return path.read_text().split("\n")[:-1]


def load_codes(paths: Paths, role: str) -> tuple[np.ndarray, np.ndarray]:
    codes = np.load(paths.codes(role))
    return codes["indices"], codes["values"]


def load_stacked(paths: Paths, role: str, features: int) -> sparse.csr_matrix:
    """Patch codes of a role as one CSR (N * P, features)."""
    return stack_codes(*load_codes(paths, role), features)
