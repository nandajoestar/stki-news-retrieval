"""Uji mode pencarian Tahap 9 (docs/desain_mode_pencarian.md, T9 sampai T13)."""
import pytest

from app.app import app
from src.mode_pencarian import bangun_mode, normalisasi_mode
from src.preprocessing import preprocess, preprocess_config
from src.search_engine import SearchEngine


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_t9_dasar_mode_identical_to_production_ranking(client):
    produksi = SearchEngine.load_or_build().ranking_penuh("banjir Jakarta")
    dasar = bangun_mode("dasar").ranking_penuh("banjir Jakarta")
    assert dasar == produksi
    j = client.get("/api/search", query_string={"q": "banjir Jakarta", "mode": "dasar"}).get_json()
    assert [r["id"] for r in j["results"]] == [i for i, _ in produksi[:10]]


def test_t10_persis_mode_keeps_word_forms():
    assert preprocess_config("pekerjaan bekerja", True, True, False) == ["pekerjaan", "bekerja"]
    assert "kerja" not in preprocess_config("pekerjaan bekerja", True, True, False)


def test_t11_protected_name_is_not_stemmed():
    e = bangun_mode("dasar_lindung")
    assert e._praproses("Bekasi") == ["bekasi"]
    assert "bekas" not in e._praproses("Bekasi")


def test_t12_unknown_mode_falls_back_to_dasar(client):
    assert normalisasi_mode("xyz") == "dasar"
    a = client.get("/api/search", query_string={"q": "banjir", "mode": "xyz"}).get_json()
    b = client.get("/api/search", query_string={"q": "banjir", "mode": "dasar"}).get_json()
    assert a["mode"] == "dasar" and [r["id"] for r in a["results"]] == [r["id"] for r in b["results"]]


def test_t13_search_page_offers_all_three_modes(client):
    html = client.get("/search", query_string={"q": "banjir"}).get_data(as_text=True)
    assert html.count("<option ") == 4   # termasuk mode hybrid (docs/desain_aplikasi_dense.md, bagian 6) and "Kata persis" in html and "Bentuk dasar (bawaan)" in html
