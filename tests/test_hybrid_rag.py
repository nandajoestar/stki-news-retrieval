"""Uji evaluasi dense/hybrid dan RAG generatif. Embedder palsu dan LLM palsu; tanpa unduhan."""
import numpy as np
import pytest

from src.dense import EmbedderPalsu, IndeksDense, rrf
from src.hybrid_eval import ranking_tiga, teks_dokumen
from src.rag_generatif import TOKEN_TIDAK, jawab, konteks_hybrid, periksa_kutipan, prompt_rag
from src.search_engine import SearchEngine


@pytest.fixture(scope="module")
def setup():
    import pandas as pd
    from src.config import DATASET_PATH
    engine = SearchEngine.load_or_build()
    df = pd.read_csv(DATASET_PATH)
    emb = EmbedderPalsu()
    indeks = IndeksDense.bangun(teks_dokumen(df), emb)
    return engine, indeks, emb


def test_ranking_tiga_has_three_systems(setup):
    engine, indeks, emb = setup
    rk = ranking_tiga(engine, indeks, emb, "polisi sabu Riau")
    assert set(rk) == {"E3", "DENSE", "HYBRID"}
    assert len(rk["HYBRID"]) == len(set(rk["HYBRID"]))         # tanpa duplikat
    assert set(rk["HYBRID"]) <= set(rk["E3"]) | set(rk["DENSE"])


def test_konteks_has_five_distinct_articles(setup):
    engine, indeks, emb = setup
    k = konteks_hybrid("polisi sabu Riau", engine, indeks, emb)
    assert len(k) == 5 and len({x["id"] for x in k}) == 5
    assert [x["nomor"] for x in k] == [1, 2, 3, 4, 5]


def test_prompt_contains_numbered_context_and_refusal_token(setup):
    engine, indeks, emb = setup
    k = konteks_hybrid("polisi sabu Riau", engine, indeks, emb)
    p = prompt_rag("polisi sabu Riau", k)
    assert "[1] " in p and "[5] " in p and TOKEN_TIDAK in p


def test_valid_citation_answer_is_accepted(setup):
    engine, indeks, emb = setup
    h = jawab("polisi sabu Riau", engine, indeks, emb, llm=lambda p: "Polisi menyita sabu [1].")
    assert h["mode"] == "llm" and h["ditolak"] is False and h["kutipan"]["valid"]


def test_citation_out_of_range_is_invalid():
    assert periksa_kutipan("Jawaban [7].", 5)["valid"] is False
    assert periksa_kutipan("Jawaban [2][3].", 5)["valid"] is True
    assert periksa_kutipan("Jawaban tanpa kutipan.", 5)["valid"] is False


def test_refusal_token_is_recognised(setup):
    engine, indeks, emb = setup
    h = jawab("harga bitcoin", engine, indeks, emb, llm=lambda p: TOKEN_TIDAK)
    assert h["ditolak"] is True


def test_llm_failure_without_fallback_reports_failure(setup):
    engine, indeks, emb = setup
    def mati(p):
        raise ConnectionError("Ollama mati")
    h = jawab("polisi sabu Riau", engine, indeks, emb, llm=mati)
    assert h["mode"] == "gagal" and h["ditolak"] is True and "LLM gagal" in h["catatan"]


def test_llm_failure_falls_back_to_extractive(setup):
    from src.rag import TanyaBerita, muat_ambang
    engine, indeks, emb = setup
    def mati(p):
        raise ConnectionError("Ollama mati")
    fb = TanyaBerita(engine, ambang=muat_ambang())
    h = jawab("banjir Jakarta", engine, indeks, emb, llm=mati, fallback=fb)
    assert h["mode"] == "ekstraktif" and "tidak aktif" in h["catatan"]


def test_rrf_used_for_hybrid_matches_manual():
    assert rrf([[1, 2], [2, 3]]) == [2, 1, 3]
