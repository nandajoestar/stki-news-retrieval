"""Uji pembanding tahap 7 pada data buatan (tanpa membaca results/ asli)."""
import json

import pandas as pd

from src.rag_pembanding import hitung


def _data():
    sinyal = pd.DataFrame({
        "id": ["a", "b", "c", "x", "y"],
        "kelompok": ["jawab"] * 3 + ["luar_korpus"] * 2,
        "cakupan_berbobot": [0.9, 0.8, 0.75, 0.6, 0.5],
        "cakupan": [1.0, 0.8, 0.75, 0.5, 0.5],
        "skor_top1": [0.3, 0.25, 0.2, 0.15, 0.1],
        "zona_cakupan_berbobot": ["cukup", "cukup", "cukup", "kurang", "kurang"],
        "zona_cakupan": ["cukup", "cukup", "cukup", "kurang", "kurang"],
        "zona_skor_top1": ["cukup", "cukup", "cukup", "kurang", "ragu"],
        "target_di_top3": [True, True, False, None, None],
    })
    meta = {"latensi_ms": {"rata": 1.2, "p95": 2.3}}
    return sinyal, meta


def test_auc_is_one_when_all_answerable_score_higher():
    t = hitung(*_data())
    auc = t[t.metrik == "AUC cakupan_berbobot"].nilai.iloc[0]
    assert auc == 1.0


def test_no_gate_baseline_rejects_nothing_and_counts_match():
    t = hitung(*_data())
    assert t[t.metrik == "penolakan benar"].nilai.iloc[0] == "0 dari 2"
    assert t[t.metrik == "pertanyaan berjawaban dijawab"].nilai.iloc[0] == "3 dari 3"


def test_target_top3_counts_only_event_queries():
    t = hitung(*_data())
    assert t[t.metrik.str.startswith("artikel target")].nilai.iloc[0] == "2 dari 3"


def test_longgar_counts_ragu_as_rejection():
    t = hitung(*_data())
    assert t[t.metrik == "penolakan benar longgar skor_top1"].nilai.iloc[0] == "2 dari 2"
