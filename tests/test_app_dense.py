"""Uji pemasangan dense, hybrid, dan Ollama ke aplikasi (docs/desain_aplikasi_dense.md, T14 sampai T18).

Memakai embedder palsu dan LLM palsu. Tidak ada unduhan model dan tidak ada Ollama.
"""
import pandas as pd
import pytest

import app.app as appmod
from src.config import DATASET_PATH
from src.dense import EmbedderPalsu, IndeksDense
from src.hybrid_eval import ranking_tiga, teks_dokumen
from src.search_engine import SearchEngine


@pytest.fixture(scope="module")
def dense_palsu():
    df = pd.read_csv(DATASET_PATH)
    emb = EmbedderPalsu()
    return emb, IndeksDense.bangun(teks_dokumen(df), emb)


@pytest.fixture
def client():
    appmod.app.config["TESTING"] = True
    c = appmod.app.test_client()
    yield c
    appmod.set_dense_untuk_tes(None)
    appmod.set_llm_untuk_tes(None)


def test_t14_search_page_offers_four_modes_including_hybrid(client):
    html = client.get("/search", query_string={"q": "banjir"}).get_data(as_text=True)
    assert html.count("<option ") == 4 and "Hybrid TF-IDF + dense" in html


def test_t15_hybrid_matches_rrf_of_tfidf_and_dense(client, dense_palsu):
    appmod.set_dense_untuk_tes(dense_palsu)
    q = "polisi sabu Riau"
    esperado = ranking_tiga(SearchEngine.load_or_build(), dense_palsu[1], dense_palsu[0], q)["HYBRID"][:10]
    j = client.get("/api/search", query_string={"q": q, "mode": "hybrid"}).get_json()
    assert [r["id"] for r in j["results"]] == esperado
    assert j["catatan"] is None


def test_t16_hybrid_without_dense_falls_back_with_note(client):
    appmod.set_dense_untuk_tes(False)
    r = client.get("/search", query_string={"q": "banjir", "mode": "hybrid"})
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "tidak tersedia" in html


def test_t17_generative_answer_with_citation_and_sources(client, dense_palsu):
    appmod.set_dense_untuk_tes(dense_palsu)
    appmod.set_llm_untuk_tes(lambda p: "Polisi menyita sabu dalam operasi tersebut [1].")
    j = client.get("/api/tanya", query_string={"q": "polisi di Riau sabu", "mesin": "generatif"}).get_json()
    assert j["mesin"] == "generatif" and j["ditolak"] is False
    assert "[1]" in j["teks"] and len(j["sumber"]) == 5


def test_t18_generative_failure_falls_back_with_note(client, dense_palsu):
    appmod.set_dense_untuk_tes(dense_palsu)
    def mati(p):
        raise ConnectionError("Ollama mati")
    appmod.set_llm_untuk_tes(mati)
    html = client.get("/tanya", query_string={"q": "banjir Jakarta", "mesin": "generatif"}).get_data(as_text=True)
    assert "tidak aktif" in html


def test_generative_without_dense_uses_extractive_with_note(client):
    appmod.set_dense_untuk_tes(False)
    j = client.get("/api/tanya", query_string={"q": "polisi di Riau sabu", "mesin": "generatif"}).get_json()
    assert j["mesin"] == "ekstraktif" and j["catatan_mesin"]
