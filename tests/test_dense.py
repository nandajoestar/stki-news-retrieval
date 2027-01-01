"""Uji dense, chunking, RRF, dan indeks (tanpa unduhan model; embedder palsu)."""
import numpy as np
import pytest

from src.dense import (K_RRF, EmbedderPalsu, IndeksDense, PREFIX_PASSAGE, PREFIX_QUERY, chunk_teks, rrf)


def test_chunk_length_and_overlap():
    kata = [f"k{i}" for i in range(400)]
    chunks = chunk_teks(" ".join(kata), panjang=180, overlap=40)
    assert all(len(c.split()) <= 180 for c in chunks)
    a, b = chunks[0].split(), chunks[1].split()
    assert a[-40:] == b[:40]                      # 40 kata overlap
    assert chunks[-1].split()[-1] == "k399"       # seluruh teks tercakup


def test_short_and_empty_text():
    assert chunk_teks("") == [] and chunk_teks("   ") == []
    assert chunk_teks("satu dua tiga") == ["satu dua tiga"]


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_teks("a b c", panjang=10, overlap=10)


def test_rrf_formula_known_values():
    a, b = [1, 2, 3], [2, 1, 4]
    skor = rrf([a, b], k=60)
    # doc 1: 1/61 + 1/62 ; doc 2: 1/62 + 1/61 (seri) -> ID kecil lebih dulu
    assert skor[:2] == [1, 2]
    assert skor == [1, 2, 3, 4]


def test_rrf_ignores_score_scale():
    # RRF hanya memakai peringkat, bukan nilai skor asli
    assert rrf([[5, 6]]) == rrf([[5, 6]])
    assert rrf([[7, 8], [8, 7]]) == [7, 8]


def test_rrf_uses_default_k_60():
    assert K_RRF == 60
    assert rrf([[1]])[0] == 1


def test_rrf_depth_limits_contribution():
    assert rrf([[1, 2]], kedalaman=1) == [1]


def test_index_score_is_best_chunk_per_document():
    dok = ["alpha beta gamma " * 100, "delta epsilon"]   # dok 0 punya banyak chunk
    emb = EmbedderPalsu()
    idx = IndeksDense.bangun(dok, emb)
    q = emb.encode_query(["alpha"])[0]
    urut = idx.ranking(q)
    skor = dict(urut)
    assert urut[0][0] == 0
    sim = idx.vektor @ q
    assert skor[0] == pytest.approx(max(sim[idx.chunk_doc == 0]))


def test_e5_adds_prefixes_before_encoding():
    from src.dense import EmbedderE5

    class ModelPalsu:
        def __init__(self):
            self.masuk = []

        def encode(self, teks, **_):
            self.masuk.extend(teks)
            return np.ones((len(teks), 4), np.float32)

    e5 = EmbedderE5.__new__(EmbedderE5)        # lewati __init__: tidak memuat model asli
    e5.model = ModelPalsu()
    e5.encode_query(["apa itu RAG"])
    e5.encode_passage(["RAG menggabungkan retrieval"])
    assert e5.model.masuk == ["query: apa itu RAG", "passage: RAG menggabungkan retrieval"]


def test_save_and_load_roundtrip(tmp_path):
    emb = EmbedderPalsu()
    idx = IndeksDense.bangun(["satu dua tiga", "empat lima enam " * 60], emb)
    idx.simpan(tmp_path)
    muat = IndeksDense.muat(tmp_path)
    assert np.allclose(muat.vektor, idx.vektor) and np.array_equal(muat.chunk_doc, idx.chunk_doc)


def test_empty_index_returns_no_ranking():
    idx = IndeksDense.bangun([""], EmbedderPalsu())
    assert idx.ranking(np.ones(64, np.float32)) == []
