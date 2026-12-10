"""Uji analisis lanjutan Tahap 6 (varian perlindungan nama diri)."""
import pandas as pd

from src.eksperimen_lanjutan import SistemLindung
from src.preprocessing import daftar_nama_diri, preprocess_config


def test_daftar_nama_diri_picks_capitalized_midsentence_words_only():
    teks = ["Warga berdemo di Bekasi. Polisi menjaga Bekasi dengan ketat. Wali kota Bekasi hadir.",
            "Harga beras naik di pasar. Pedagang menjual beras murah. Pembeli membeli beras lagi."]
    daftar = daftar_nama_diri(teks, min_muncul=3, rasio=0.9)
    assert "bekasi" in daftar
    assert "beras" not in daftar and "polisi" not in daftar      # huruf kecil / awal kalimat


def test_protected_words_skip_stemming_and_default_is_unchanged():
    assert preprocess_config("Bekasi") == ["bekas"]
    assert preprocess_config("Bekasi", lindungi=frozenset({"bekasi"})) == ["bekasi"]
    assert preprocess_config("membekas", lindungi=frozenset({"bekasi"})) == ["bekas"]   # kata lain tetap di-stem
    assert preprocess_config("Pemerintah menaikkan harga") == preprocess_config("Pemerintah menaikkan harga", lindungi=None)


def test_protection_removes_false_match_between_name_and_common_word():
    korpus = pd.DataFrame({"Judul": ["Banjir Bekasi", "Barang bekas dijual murah", "Gempa Maluku"],
                           "Content": ["Banjir merendam rumah warga Bekasi.", "Toko menjual barang bekas dengan harga murah.",
                                       "Gempa guncang Maluku Utara."]})
    biasa = SistemLindung(korpus, frozenset())
    lindung = SistemLindung(korpus, frozenset({"bekasi"}))
    assert {d for d, _ in biasa.cari("Bekasi")} == {0, 1}            # salah cocok dengan "bekas"
    assert {d for d, _ in lindung.cari("Bekasi")} == {0}
