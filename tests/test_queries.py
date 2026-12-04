"""Uji query uji: python -m pytest tests/test_queries.py"""
import pytest

from src.check_queries import QUERIES_PATH, validasi

pytestmark = pytest.mark.skipif(not QUERIES_PATH.exists(), reason="data/queries.csv belum dibuat")


def test_queries_pass_all_checks():
    hasil = validasi()
    assert hasil["masalah"] == [], "\n".join(hasil["masalah"])
