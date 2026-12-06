"""Uji BM25: dibandingkan dengan hitungan padat independen."""
import math

import pytest

from src.bm25 import Bm25Model

DOK = [["beras", "naik", "pasar"], ["gempa", "bumi", "laut"], ["beras", "gempa", "pasar", "pasar"], ["pasar"]]


def _padat(model, query, k1, b):
    n = len(DOK)
    avgdl = sum(len(d) for d in DOK) / n
    out = []
    for d in DOK:
        skor = 0.0
        for t in set(query):
            df = sum(t in x for x in DOK)
            if df == 0:
                continue
            f = d.count(t)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            skor += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        out.append(skor)
    return out


@pytest.mark.parametrize("k1,b", [(1.2, 0.75), (2.0, 0.5), (1.5, 1.0), (1.2, 0.0)])
def test_matches_independent_dense_computation(k1, b):
    m = Bm25Model(k1, b).fit(DOK)
    for q in (["beras"], ["beras", "pasar"], ["gempa", "xyz", "gempa"], ["pasar"]):
        s = m.skor(q)
        assert [s.get(i, 0.0) for i in range(len(DOK))] == pytest.approx(_padat(m, q, k1, b), abs=1e-12)


def test_idf_is_positive_even_for_very_common_term():
    m = Bm25Model().fit([["a"], ["a"], ["a"], ["a"]])
    assert m.idf["a"] > 0


def test_unknown_terms_give_no_scores():
    assert Bm25Model().fit(DOK).skor(["xyz", "abc"]) == {}


def test_b_zero_ignores_document_length():
    m = Bm25Model(1.2, 0.0).fit([["x", "y"], ["x"] + ["z"] * 20])
    s = m.skor(["x"])
    assert s[0] == pytest.approx(s[1])           # tanpa normalisasi panjang, skor sama
    m2 = Bm25Model(1.2, 1.0).fit([["x", "y"], ["x"] + ["z"] * 20])
    s2 = m2.skor(["x"])
    assert s2[0] > s2[1]                         # dengan normalisasi, dokumen pendek menang
