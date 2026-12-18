from __future__ import annotations

import pytest
from hydra import compose, initialize_config_dir

from citypedia.paths import CONF_DIR


@pytest.fixture
def load_config():
    """Compose the config tree with overrides, as a stage entry point does."""

    def _load(*overrides: str):
        with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
            return compose(config_name="config", overrides=list(overrides))

    return _load
