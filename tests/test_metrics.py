"""Uji metrik evaluasi dengan contoh yang dihitung tangan."""
import math

import pytest

from src.metrics import (average_precision, metrik_query, ndcg_at_k, precision_at_k,
                         r_precision, recall_at_k, reciprocal_rank)

RANKED = [3, 1, 7, 2, 9]
RELEVAN = {1, 2, 5}      # 5 tidak pernah ditemukan


def test_precision_and_recall():
    assert precision_at_k(RANKED, RELEVAN, 2) == pytest.approx(0.5)
    assert precision_at_k(RANKED, RELEVAN, 5) == pytest.approx(2 / 5)
    assert recall_at_k(RANKED, RELEVAN, 5) == pytest.approx(2 / 3)


def test_r_precision_uses_number_of_relevant():
    assert r_precision(RANKED, RELEVAN) == pytest.approx(1 / 3)       # 3 teratas: hanya id 1


def test_average_precision_counts_missing_relevant_as_zero():
    # relevan ditemukan di peringkat 2 dan 4: (1/2 + 2/4) / 3 dokumen relevan
    assert average_precision(RANKED, RELEVAN) == pytest.approx((1 / 2 + 2 / 4) / 3)


def test_ndcg_binary():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, RELEVAN, 10) == pytest.approx(dcg / ideal)


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, RELEVAN) == pytest.approx(0.5)
    assert reciprocal_rank([8, 9], RELEVAN) == 0.0


def test_perfect_ranking_scores_one():
    m = metrik_query([1, 2, 5, 7], {1, 2, 5})
    assert m["AP"] == pytest.approx(1) and m["nDCG@10"] == pytest.approx(1) and m["RR"] == 1
    assert m["R-Precision"] == pytest.approx(1)


def test_empty_ranking_scores_zero_and_empty_relevant_raises():
    m = metrik_query([], {1})
    assert m["AP"] == 0 and m["P@10"] == 0 and m["RR"] == 0
    with pytest.raises(ValueError):
        metrik_query([1, 2], set())
