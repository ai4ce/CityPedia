from __future__ import annotations

import os

import pytest

from citypedia.backbones import pe_core


def test_missing_source_stops_with_the_instructions(monkeypatch, tmp_path):
    monkeypatch.delenv(pe_core.SOURCE_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=pe_core.SOURCE_VARIABLE):
        pe_core._source()
    monkeypatch.setenv(pe_core.SOURCE_VARIABLE, str(tmp_path))
    with pytest.raises(RuntimeError, match="not a clone"):
        pe_core._source()


@pytest.mark.skipif(not os.environ.get(pe_core.SOURCE_VARIABLE), reason="no PE-Core source")
def test_the_source_defines_the_model():
    pytest.importorskip("einops")
    pytest.importorskip("ftfy")
    pe, transforms = pe_core._source()
    assert pe_core.ARCHITECTURE in pe.PE_VISION_CONFIG
    assert callable(transforms.get_image_transform)
