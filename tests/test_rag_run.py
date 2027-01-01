"""Uji runner RAG generatif dengan embedder dan LLM palsu (tanpa Ollama, tanpa unduhan)."""
import pandas as pd
import pytest

from src.dense import EmbedderPalsu, IndeksDense
from src.hybrid_eval import teks_dokumen
from src.rag_generatif import TOKEN_TIDAK
from src.rag_generatif_run import KOLOM, daftar_pertanyaan, jalankan, ringkas
from src.search_engine import SearchEngine


@pytest.fixture(scope="module")
def setup():
    from src.config import DATASET_PATH
    engine = SearchEngine.load_or_build()
    df = pd.read_csv(DATASET_PATH)
    emb = EmbedderPalsu()
    return engine, IndeksDense.bangun(teks_dokumen(df), emb), emb


def test_daftar_has_23_questions_with_right_groups():
    d = daftar_pertanyaan()
    assert len(d) == 23
    assert set(d.kelompok) == {"peristiwa", "topik", "penolakan"}
    assert set(d[d.kelompok == "penolakan"].id) == {"Q38", "Q39", "Q40"}
    assert (d.kelompok == "topik").sum() == 2


def test_run_output_columns_and_h7_blank(setup):
    engine, indeks, emb = setup
    d = daftar_pertanyaan().head(3)
    out = jalankan(d, engine, indeks, emb, llm=lambda p: "Jawaban [1].")
    assert list(out.columns) == KOLOM and len(out) == 3
    assert (out.h7_nilai == "").all()


def test_refusal_questions_counted_by_ringkas(setup):
    engine, indeks, emb = setup
    d = daftar_pertanyaan()
    llm = lambda p: TOKEN_TIDAK if "bitcoin" in p or "satelit" in p or "beras" in p else "Jawaban [1]."
    out = jalankan(d, engine, indeks, emb, llm=llm)
    r = ringkas(out)
    assert r["n_pertanyaan"] == 23 and r["n_mode_gagal"] == 0
    assert "h8_penolakan_benar_dari_3" in r and isinstance(r["h8_terpenuhi"], bool)


def test_llm_failure_is_recorded_not_crashed(setup):
    engine, indeks, emb = setup
    def mati(p):
        raise ConnectionError("Ollama mati")
    out = jalankan(daftar_pertanyaan().head(2), engine, indeks, emb, llm=mati)
    assert (out["mode"] == "gagal").all()
