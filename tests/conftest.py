"""Konfigurasi pytest: cegah pengujian menulis ke cache stemming asli (data/index)."""
import pytest

from src import preprocessing as pp


@pytest.fixture(autouse=True)
def cache_stemming_sementara(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "STEM_CACHE_PATH", tmp_path / "stem_cache_uji.json")
