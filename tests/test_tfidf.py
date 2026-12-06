"""Uji TF-IDF, cosine, dan fungsi ranking: python -m pytest tests/test_tfidf.py"""
import math

import numpy as np
import pandas as pd
import pytest

from src.search_engine import SearchEngine
from src.tfidf import TfidfModel

DOKUMEN = [["beras", "naik", "pasar"], ["gempa", "bumi", "laut"], ["beras", "gempa", "pasar", "pasar"], ["pasar"]]


def _dense(model, tokens):
    """Hitung cosine secara independen dengan matriks padat (numpy)."""
    vocab = sorted(model.idf)
    idx = {t: i for i, t in enumerate(vocab)}

    def vec(toks):
        v = np.zeros(len(vocab))
        for t in set(toks):
            if t in idx:
                v[idx[t]] = (1 + math.log10(toks.count(t))) * model.idf[t]
        n = np.linalg.norm(v)
        return v / n if n else v

    return np.array([vec(d) @ vec(tokens) for d in DOKUMEN])


def test_idf_formula():
    m = TfidfModel().fit(DOKUMEN)
    assert m.idf["pasar"] == pytest.approx(math.log10(4 / 3) + 1)
    assert m.idf["laut"] == pytest.approx(math.log10(4 / 1) + 1)


def test_inverted_index_cosine_equals_dense_matrix():
    m = TfidfModel().fit(DOKUMEN)
    for q in (["beras"], ["beras", "pasar", "pasar"], ["gempa", "laut", "xyz"], ["pasar"]):
        skor = m.cosine_scores(m.transform_query(q))
        indeks = np.array([skor.get(i, 0.0) for i in range(len(DOKUMEN))])
        assert indeks == pytest.approx(_dense(m, q), abs=1e-12)


def test_query_without_known_terms_gives_empty_vector():
    m = TfidfModel().fit(DOKUMEN)
    assert m.transform_query(["xyz", "abc"]) == {}


@pytest.fixture
def mini_engine(tmp_path):
    csv = tmp_path / "mini.csv"
    isi = "Harga beras di pasar naik tajam pekan ini."
    pd.DataFrame({
        "Judul": ["Beras naik", "Beras naik", "Gempa Maluku", "Timnas menang"],
        "Waktu": ["1 Jan 2025"] * 4, "Link": list("abcd"),
        "Content": [isi, isi, "Gempa bumi magnitudo 5 guncang Maluku Utara.", "Tim nasional sepak bola menang."],
        "tag1": [None] * 4, "tag2": [None] * 4, "tag3": [None] * 4, "tag4": [None] * 4, "tag5": [None] * 4,
        "source": ["kompas"] * 4,
    }).to_csv(csv, index=False)
    return SearchEngine.build(csv, verbose=False)


def test_ties_are_ordered_by_id(mini_engine):
    ranking = mini_engine.ranking_penuh("harga beras")
    assert [i for i, _ in ranking[:2]] == [0, 1]          # dua dokumen kembar: ID kecil lebih dulu
    assert ranking[0][1] == pytest.approx(ranking[1][1])


def test_peringkat_is_pessimistic_for_ties(mini_engine):
    assert mini_engine.peringkat("harga beras", 0) == 2   # seri dengan dokumen 1
    assert mini_engine.peringkat("harga beras", 1) == 2
    assert mini_engine.peringkat("harga beras", 3) is None  # tidak ada term yang cocok


def test_jelaskan_contributions_sum_to_cosine_score(mini_engine):
    skor = dict(mini_engine.ranking_penuh("harga beras pasar"))
    rincian = mini_engine.jelaskan("harga beras pasar", 0)
    assert sum(r["kontribusi"] for r in rincian) == pytest.approx(skor[0])
    assert any("beras" in r["kata_asli"] for r in rincian)


def test_search_top_k_edge_cases(mini_engine):
    assert mini_engine.search("harga beras", top_k=0) == []
    assert mini_engine.search("", top_k=5) == []
    assert len(mini_engine.search("harga beras", top_k=100)) == 2


def test_raw_tf_option_changes_weights_but_stays_normalized():
    docs = [["a", "a", "a", "b"], ["b", "c"], ["a", "c", "c"]]
    log, raw = TfidfModel("log").fit(docs), TfidfModel("raw").fit(docs)
    assert log.doc_vectors[0]["a"] != pytest.approx(raw.doc_vectors[0]["a"])
    for v in raw.doc_vectors:
        assert sum(w * w for w in v.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        TfidfModel("lain")
