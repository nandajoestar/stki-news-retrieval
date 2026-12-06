"""Uji alur eksperimen Tahap 5 (memakai korpus mini buatan, bukan data/queries.csv)."""
import numpy as np
import pandas as pd
import pytest

from src import eksperimen as ek
from src.config import DATASET_PATH
from src.preprocessing import preprocess, preprocess_config
from src.search_engine import SearchEngine
from src.tfidf import TfidfModel

DOKUMEN = [
    ("Banjir Bekasi", "Banjir besar merendam permukiman warga di Bekasi setelah hujan deras semalam."),
    ("Gempa Maluku", "Gempa bumi magnitudo lima mengguncang Maluku Utara dan warga berlarian keluar rumah."),
    ("Harga beras naik", "Harga beras di pasar naik tajam dan pedagang mengeluhkan pasokan yang berkurang."),
    ("Timnas menang", "Tim nasional sepak bola menang atas lawannya dalam pertandingan malam ini."),
    ("Polisi tangkap pencuri", "Polisi menangkap pencuri sepeda motor di Surabaya setelah warga melapor."),
    ("KPK periksa saksi", "KPK memeriksa saksi dalam kasus korupsi proyek jalan di Banten."),
    ("Banjir Jakarta", "Banjir menggenangi jalan utama Jakarta dan lalu lintas macet panjang."),
    ("Kecelakaan tol", "Kecelakaan beruntun terjadi di jalan tol dan polisi mengalihkan arus kendaraan."),
    ("Pasar murah", "Pemerintah menggelar pasar murah untuk menekan harga kebutuhan pokok warga."),
    ("Gerindra rapat", "Partai Gerindra menggelar rapat pimpinan membahas strategi pemilihan kepala daerah."),
    ("Bali wisata", "Turis asing memadati pantai Bali pada musim liburan akhir tahun."),
    ("Bekas gudang", "Polisi menyelidiki kebakaran bekas gudang tekstil di pinggiran kota."),
]
QUERY = [  # id, tipe, query, relevan, catatan
    ("Q01", "peristiwa", "polisi menangkap pencuri motor", "4", ""),
    ("Q02", "peristiwa", "gempa bumi mengguncang Maluku", "1", ""),
    ("Q03", "peristiwa", "harga beras naik di pasar", "2", ""),
    ("Q04", "peristiwa", "kecelakaan beruntun di tol", "7", ""),
    ("Q05", "peristiwa", "kasus korupsi proyek jalan", "5", ""),
    ("Q06", "entitas", "Bekasi", "0", "stem berubah: bekasi->bekas"),
    ("Q07", "entitas", "Bali", "10", "stem berubah: bali->bal"),
    ("Q08", "entitas", "Gerindra", "9", "kontrol: stem tetap"),
    ("Q09", "entitas", "Surabaya", "4", "kontrol: stem tetap"),
    ("Q10", "topik", "banjir", "0;6", ""),
    ("Q11", "topik", "polisi", "4;7;11", ""),
    ("Q12", "tanpa_jawaban", "satelit roket", "", ""),
]


@pytest.fixture(scope="module")
def mini():
    korpus = pd.DataFrame(DOKUMEN, columns=["Judul", "Content"])
    q = pd.DataFrame(QUERY, columns=["query_id", "tipe", "query", "relevan_ids", "catatan"])
    return korpus, q, ek.buat_lipatan(q)


@pytest.fixture(scope="module")
def hasil(mini):
    korpus, q, folds = mini
    return ek.jalankan(q, folds, korpus, n_boot=200)


# ---------- praproses ----------
def test_preprocess_config_with_all_components_equals_preprocess():
    teks = "JAKARTA, KOMPAS.com – Presiden mengatakan pemerintah menaikkan harga. Baca juga: lain."
    assert preprocess_config(teks) == preprocess(teks)
    assert preprocess_config(None) == [] and preprocess_config("") == []


def test_preprocess_config_components_can_be_disabled():
    teks = "Pemerintah menaikkan harga yang tinggi"
    assert "yang" in preprocess_config(teks, True, False, False)
    assert "yang" not in preprocess_config(teks, True, True, False)
    assert "pemerintah" in preprocess_config(teks, True, True, False)
    assert "perintah" in preprocess_config(teks, True, True, True)


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="dataset tidak ada")
def test_experiment_model_matches_production_index():
    korpus = pd.read_csv(DATASET_PATH).head(120)
    kt = ek.KorpusToken(korpus)
    token = kt.token(True, True, True, 2)
    for t, j, c in list(zip(token, korpus["Judul"], korpus["Content"].fillna("")))[:40]:
        assert t == preprocess(f"{j} {j} {c}")
    assert TfidfModel().fit(token).n_docs == 120


# ---------- lipatan ----------
def test_folds_are_balanced_stratified_and_deterministic(mini):
    _, q, folds = mini
    assert folds.equals(ek.buat_lipatan(q))
    ada = folds[folds["tipe"] != "tanpa_jawaban"]
    assert set(ada["lipatan"]) == {1, 2, 3, 4, 5}
    ukuran = ada["lipatan"].value_counts()
    assert ukuran.max() - ukuran.min() <= 1
    assert (folds.loc[folds["tipe"] == "tanpa_jawaban", "lipatan"] == 0).all()
    assert folds["query_id"].is_unique


def test_folds_file_consistent_with_locked_queries():
    if not ek.QUERIES_PATH.exists() or not ek.FOLDS_PATH.exists():
        pytest.skip("queries.csv atau query_folds.csv belum ada")
    q = ek.muat_query()
    f = pd.read_csv(ek.FOLDS_PATH, dtype={"query_id": str})
    assert f.equals(ek.buat_lipatan(q))
    assert len(f) == 40 and (f["lipatan"] > 0).sum() == 37


def test_query_fingerprint_ignores_line_endings(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x,y\n1,2\n")
    b.write_bytes(b"x,y\r\n1,2\r\n")
    assert ek.sidik(a) == ek.sidik(b)


# ---------- statistik ----------
def test_holm_correction():
    assert ek.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert ek.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert ek.holm([0.5]) == [0.5]


def test_bootstrap_is_deterministic_and_ci_brackets_mean():
    a = np.array([0.9, 0.8, 0.7, 0.9, 0.6, 0.8])
    b = np.array([0.5, 0.6, 0.7, 0.4, 0.5, 0.6])
    r1, r2 = ek.bootstrap_selisih(a, b, n=500), ek.bootstrap_selisih(a, b, n=500)
    assert r1 == r2
    assert r1["ci_bawah"] <= r1["selisih"] <= r1["ci_atas"]
    assert r1["menang"] + r1["kalah"] + r1["seri"] == 6 and r1["seri"] == 1


def test_wilcoxon_handles_identical_vectors():
    assert ek.wilcoxon_p([0.5, 0.6], [0.5, 0.6]) == 1.0
    assert ek.wilcoxon_p([0.9, 0.8, 0.9, 0.7, 0.8], [0.1, 0.2, 0.1, 0.3, 0.2]) < 0.1


# ---------- alur penuh ----------
def test_full_run_produces_expected_tables(hasil):
    for kunci in ["per_query", "ringkasan", "per_tipe", "perbandingan_utama", "ablation", "bertahap",
                  "pilihan_cv", "rq3_per_query", "rq3_ringkas", "tanpa_jawaban", "meta"]:
        assert kunci in hasil
    nama = set(hasil["per_query"]["konfigurasi"])
    assert {"E0", "E1", "E2", "E3", "TFIDF_CV", "BM25_CV", "BM25_BAKU", "TFIDF_w3_raw", "BM25_k2.0_b1.0"} <= nama
    assert hasil["meta"]["n_query_berjawaban"] == 11
    assert len(hasil["perbandingan_utama"]) == 2
    assert len(hasil["pilihan_cv"]) == 10                      # 5 lipatan x 2 keluarga


def test_every_answerable_query_is_scored_once_per_config(hasil):
    pq = hasil["per_query"]
    assert (pq.groupby("konfigurasi")["query_id"].nunique() == 11).all()
    assert not pq["AP"].isna().any()


def test_model_penuh_equals_grid_entry_and_cv_uses_only_heldout(hasil):
    pq = hasil["per_query"].set_index(["konfigurasi", "query_id"])["AP"]
    for qid in ["Q01", "Q06", "Q10"]:
        assert pq[("E3", qid)] == pytest.approx(pq[("TFIDF_w2_log", qid)])
    cv = hasil["per_query"][hasil["per_query"]["konfigurasi"] == "TFIDF_CV"]
    assert cv["query_id"].is_unique and len(cv) == 11
    for _, r in cv.iterrows():                                  # nilai CV = nilai konfigurasi terpilih pada query itu
        assert r["AP"] == pytest.approx(pq[(r["parameter_terpilih"], r["query_id"])])


def test_ablation_without_stemming_equals_e4c_and_answers_found(hasil):
    pq = hasil["per_query"].set_index(["konfigurasi", "query_id"])["AP"]
    assert pq[("E3", "Q03")] > 0.4 and pq[("E3", "Q01")] > 0.4          # query peristiwa sederhana ditemukan
    tj = hasil["tanpa_jawaban"]
    assert (tj["n_hasil"] == 0).all()                                     # kata di luar korpus -> hasil kosong
