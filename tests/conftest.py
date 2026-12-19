"""Konfigurasi pytest: seluruh sesi tes tidak boleh menulis ke cache stemming asli (data/index)."""
import pytest

from src import preprocessing as pp


@pytest.fixture(scope="session", autouse=True)
def cache_stemming_sementara(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(pp, "STEM_CACHE_PATH", tmp_path_factory.mktemp("cache") / "stem_cache_uji.json")
    yield
    mp.undo()
