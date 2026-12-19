"""Uji RAG ekstraktif dan alur evaluasinya (korpus mini buatan, tanpa jaringan dan tanpa LLM sungguhan)."""
import json

import pandas as pd
import pytest

from src import eksperimen_rag as er
from src.check_rag_data import LATIHAN_PATH, UJI_PATH, validasi
from src.rag import (AMBANG_PATH, TanyaBerita, bangun_prompt, periksa_kutipan, pisah_kalimat, term_query, zona)
from src.search_engine import SearchEngine

DOKUMEN = [
    ("Banjir Bekasi", "Banjir besar merendam permukiman warga di Bekasi setelah hujan deras semalam. Ratusan rumah terendam hingga setinggi satu meter. Petugas mengevakuasi warga ke posko pengungsian."),
    ("Gempa Maluku", "Gempa bumi magnitudo lima mengguncang Maluku Utara pada Senin pagi. Warga berlarian keluar rumah karena panik. Belum ada laporan korban jiwa dari badan penanggulangan bencana."),
    ("Harga beras naik", "Harga beras di pasar tradisional naik tajam pekan ini. Pedagang mengeluhkan pasokan yang berkurang dari daerah penghasil. Pemerintah menjanjikan operasi pasar untuk menekan harga."),
    ("Timnas menang", "Tim nasional sepak bola menang tiga gol tanpa balas dalam laga malam ini. Pelatih memuji kerja sama lini tengah. Pertandingan berikutnya digelar pekan depan."),
    ("KPK periksa saksi", "KPK memeriksa saksi dalam kasus korupsi proyek jalan di Banten. Penyidik menyita dokumen dari kantor dinas. Pemeriksaan akan dilanjutkan pekan depan."),
]
AMBANG = {"sinyal": {"cakupan_berbobot": {"t_lo": 0.7, "t_hi": 0.7}, "cakupan": {"t_lo": 0.7, "t_hi": 0.7},
                     "skor_top1": {"t_lo": 0.05, "t_hi": 0.05}}}


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    csv = tmp_path_factory.mktemp("rag") / "mini.csv"
    pd.DataFrame({"Judul": [d[0] for d in DOKUMEN], "Waktu": ["1 Jan 2025"] * 5, "Link": list("abcde"),
                  "Content": [d[1] for d in DOKUMEN], "tag1": [None] * 5, "tag2": [None] * 5, "tag3": [None] * 5,
                  "tag4": [None] * 5, "tag5": [None] * 5, "source": ["kompas"] * 5}).to_csv(csv, index=False)
    return SearchEngine.build(csv, verbose=False)


# ---------- komponen kecil ----------
def test_pisah_kalimat_keeps_decimal_numbers_together():
    k = pisah_kalimat("Anggaran naik Rp 42,7 miliar pada Senin. Warga protes! Polisi datang.")
    assert len(k) == 3 and "42,7" in k[0]


def test_term_query_unique_and_ordered():
    assert term_query("banjir banjir Bekasi") == ["banjir", "bekas"]


def test_zona_boundaries():
    assert [zona(v, 0.5, 0.5) for v in (0.49, 0.5, 0.9)] == ["kurang", "cukup", "cukup"]
    assert [zona(v, 0.4, 0.8) for v in (0.39, 0.4, 0.8, 0.81)] == ["kurang", "ragu", "ragu", "cukup"]


def test_tentukan_ambang_separated_and_overlapping():
    a = er.tentukan_ambang([0.7, 0.9, 1.0], [0.4, 0.6])
    assert a["terpisah"] and a["t_lo"] == a["t_hi"] == pytest.approx(0.65)
    b = er.tentukan_ambang([0.62, 0.9], [0.5, 0.71])
    assert not b["terpisah"] and b["t_lo"] == 0.62 and b["t_hi"] == 0.71


def test_auc_perfect_and_ties():
    assert er.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert er.auc([0.5], [0.5]) == 0.5


# ---------- sinyal dan gerbang ----------
def test_signals_are_lower_for_out_of_corpus_terms(engine):
    tb = TanyaBerita(engine, ambang=AMBANG)
    ada = tb.hitung_sinyal("banjir Bekasi")[0]
    luar = tb.hitung_sinyal("harga bitcoin hari ini")[0]
    assert ada["cakupan_berbobot"] > 0.99 and luar["cakupan_berbobot"] < 0.7
    assert tb.hitung_sinyal("")[0] == {"cakupan_berbobot": 0.0, "cakupan": 0.0, "skor_top1": 0.0}


def test_answers_in_corpus_question_with_valid_citation(engine):
    tb = TanyaBerita(engine, ambang=AMBANG)
    h = tb.jawab("banjir di Bekasi")
    assert not h.ditolak and h.zona == "cukup" and h.mode == "ekstraktif"
    assert h.jawaban[0]["nomor"] == 1 and "Bekasi" in h.jawaban[0]["kalimat"]
    assert periksa_kutipan(h, engine)["valid"] and len(h.sumber) <= 5


def test_refuses_out_of_corpus_question_but_still_lists_nearest_sources(engine):
    h = TanyaBerita(engine, ambang=AMBANG).jawab("harga bitcoin hari ini")
    assert h.ditolak and h.zona == "kurang" and h.jawaban == [] and h.sumber and "tidak cukup" in h.alasan.lower()


def test_empty_question_is_refused(engine):
    assert TanyaBerita(engine, ambang=AMBANG).jawab("").ditolak


def test_fabricated_sentence_is_detected_by_citation_check(engine):
    h = TanyaBerita(engine, ambang=AMBANG).jawab("banjir di Bekasi")
    h.jawaban[0]["kalimat"] = "Kalimat karangan yang tidak ada di artikel."
    assert not periksa_kutipan(h, engine)["valid"]


# ---------- mode LLM (palsu) ----------
def _tb(engine, llm):
    return TanyaBerita(engine, ambang=AMBANG, llm=llm)


def test_llm_answer_with_valid_citation_is_used(engine):
    h = _tb(engine, lambda p: "Banjir merendam permukiman di Bekasi [1].").jawab("banjir di Bekasi", mode="llm")
    assert h.mode == "llm" and "[1]" in h.teks_llm and periksa_kutipan(h, engine)["valid"]


def test_llm_prompt_contains_only_evidence_sentences(engine):
    dilihat = []
    _tb(engine, lambda p: dilihat.append(p) or "Banjir di Bekasi [1].").jawab("banjir di Bekasi", mode="llm")
    assert "Bekasi" in dilihat[0] and "Gempa bumi magnitudo" not in dilihat[0]
    assert dilihat[0] == bangun_prompt("banjir di Bekasi", TanyaBerita(engine, ambang=AMBANG).jawab("banjir di Bekasi").jawaban)


def test_llm_invalid_citation_falls_back_to_extractive(engine):
    h = _tb(engine, lambda p: "Jawaban dengan kutipan salah [9].").jawab("banjir di Bekasi", mode="llm")
    assert h.mode == "ekstraktif" and "aturan kutipan" in h.catatan and h.jawaban


def test_llm_can_refuse_and_failures_fall_back(engine):
    assert _tb(engine, lambda p: "TIDAK CUKUP").jawab("banjir di Bekasi", mode="llm").ditolak

    def mati(prompt):
        raise ConnectionError("Ollama tidak aktif")
    h = _tb(engine, mati).jawab("banjir di Bekasi", mode="llm")
    assert h.mode == "ekstraktif" and "LLM gagal" in h.catatan and not h.ditolak
    assert "tidak tersedia" in _tb(engine, None).jawab("banjir di Bekasi", mode="llm").catatan


# ---------- evaluasi ----------
def test_evaluasi_produces_all_tables_on_mini_data(engine):
    q = pd.DataFrame([("Q01", "peristiwa", "banjir di Bekasi", "0"), ("Q02", "peristiwa", "gempa Maluku", "1"),
                      ("Q03", "peristiwa", "harga beras naik", "2"), ("Q31", "topik", "banjir", "0"),
                      ("Q33", "topik", "gempa bumi", "1"), ("Q38", "tanpa_jawaban", "harga bitcoin hari ini", "")],
                     columns=["query_id", "tipe", "query", "relevan_ids"])
    uji = pd.DataFrame([("U01", "jadwal sholat hari ini", "sholat", "")], columns=["id", "pertanyaan", "kata_kunci_absen", "catatan"])
    h = er.evaluasi(engine, q, uji, AMBANG)
    assert set(h) == {"rag_sinyal_uji", "rag_ringkasan", "rag_jawaban", "rag_penilaian_manual", "meta_rag"}
    assert len(h["rag_sinyal_uji"]) == 7 and len(h["rag_ringkasan"]) == 3
    u = h["rag_ringkasan"].set_index("sinyal").loc["cakupan_berbobot"]
    assert u.n_jawab == 5 and u.n_luar == 2 and u.penolakan_benar_ketat == 2 and u.penolakan_keliru == 0
    assert len(h["rag_penilaian_manual"]) == 5 and (h["rag_penilaian_manual"]["nilai"] == "").all()
    assert h["meta_rag"]["hipotesis"]["H3_kutipan_valid_100_persen"]


# ---------- berkas data dan kunci ----------
def test_rag_data_files_are_valid():
    if not (LATIHAN_PATH.exists() and UJI_PATH.exists()):
        pytest.skip("berkas data RAG belum ada")
    assert validasi()["masalah"] == []


def test_threshold_file_matches_development_file():
    if not AMBANG_PATH.exists():
        pytest.skip("rag_ambang.json belum ada")
    a = json.loads(AMBANG_PATH.read_text(encoding="utf-8"))
    assert a["sidik_latihan"] == er.ek.sidik(LATIHAN_PATH)
    assert set(a["sinyal"]) == {"cakupan_berbobot", "cakupan", "skor_top1"}
    assert all(v["t_lo"] <= v["t_hi"] for v in a["sinyal"].values())


def test_test_file_fingerprint_is_locked():
    if not UJI_PATH.exists():
        pytest.skip("berkas uji belum ada")
    assert er.ek.sidik(UJI_PATH) == er.SIDIK_UJI
