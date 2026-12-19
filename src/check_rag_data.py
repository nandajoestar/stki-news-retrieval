"""Pemeriksa data RAG: python -m src.check_rag_data

Memastikan kueri latihan dan kueri uji luar korpus sah:
  * struktur kolom, ID unik, komposisi (8 jawab + 8 luar korpus latihan; 12 luar korpus uji)
  * kueri latihan 'jawab': target tidak beririsan dengan kunci 40 query terkunci, tidak memuat judul,
    tidak menyalin 3 kata berurutan dari artikel target
  * kueri 'luar_korpus': kata kunci topik muncul di dalam pertanyaan dan benar-benar tidak ada di korpus
    (teks mentah dan bentuk hasil stemming)
  * tidak ada pertanyaan yang sama dengan 40 query terkunci
"""
import re
import sys

import pandas as pd

from .check_queries import _kata, _ngram, muat_korpus
from .config import BASE_DIR, DATASET_PATH
from .eksperimen import QUERIES_PATH, muat_query
from .preprocessing import stem_tokens
from .search_engine import SearchEngine

LATIHAN_PATH = BASE_DIR / "data" / "rag_latihan.csv"
UJI_PATH = BASE_DIR / "data" / "rag_uji_luar_korpus.csv"
KOLOM_LATIHAN = ["id", "tipe", "pertanyaan", "target_id", "kata_kunci_absen", "catatan"]
KOLOM_UJI = ["id", "pertanyaan", "kata_kunci_absen", "catatan"]


def _cek_absen(baris, df_teks, indeks, masalah, kode):
    kata_list = [k for k in re.split(r"[;,\s]+", baris["kata_kunci_absen"].lower()) if k]
    if not kata_list:
        masalah.append(f"{kode}: kata_kunci_absen kosong")
    for k in kata_list:
        if k not in baris["pertanyaan"].lower():
            masalah.append(f"{kode}: kata kunci absen '{k}' tidak muncul di dalam pertanyaan")
        n = int(df_teks.str.contains(r"\b" + re.escape(k) + r"\b", regex=True).sum())
        if n:
            masalah.append(f"{kode}: kata '{k}' ternyata ada di {n} artikel")
        st = stem_tokens([k])[0]
        if st in indeks:
            masalah.append(f"{kode}: bentuk stem '{st}' ada di {len(indeks[st])} artikel")


def validasi(latihan_path=LATIHAN_PATH, uji_path=UJI_PATH, queries_path=QUERIES_PATH, engine=None) -> dict:
    masalah = []
    lat = pd.read_csv(latihan_path, dtype=str, keep_default_na=False)
    uji = pd.read_csv(uji_path, dtype=str, keep_default_na=False)
    if list(lat.columns) != KOLOM_LATIHAN:
        return {"masalah": [f"kolom latihan harus {KOLOM_LATIHAN}"], "ringkasan": {}}
    if list(uji.columns) != KOLOM_UJI:
        return {"masalah": [f"kolom uji harus {KOLOM_UJI}"], "ringkasan": {}}
    engine = engine or SearchEngine.load_or_build()
    df = muat_korpus()
    teks = df["teks"].str.lower()
    indeks = engine.model.inverted_index

    semua_id = list(lat["id"]) + list(uji["id"])
    if len(set(semua_id)) != len(semua_id):
        masalah.append("ID tidak unik")
    jumlah = lat["tipe"].value_counts().to_dict()
    if jumlah != {"jawab": 8, "luar_korpus": 8}:
        masalah.append(f"komposisi latihan {jumlah}, seharusnya 8 jawab dan 8 luar_korpus")
    if len(uji) != 12:
        masalah.append(f"kueri uji luar korpus berjumlah {len(uji)}, seharusnya 12")

    q = muat_query(queries_path)
    terkunci = set()
    for r in q["relevan_ids"]:
        terkunci |= {int(x) for x in r.split(";") if x}
    teks_terkunci = {t.lower().strip() for t in q["query"]}

    for _, r in lat.iterrows():
        if r["pertanyaan"].lower().strip() in teks_terkunci:
            masalah.append(f"{r['id']}: pertanyaan sama dengan salah satu query terkunci")
        if r["tipe"] == "jawab":
            if not r["target_id"].isdigit() or not 0 <= int(r["target_id"]) < len(df):
                masalah.append(f"{r['id']}: target_id tidak valid")
                continue
            tgt = int(r["target_id"])
            if tgt in terkunci:
                masalah.append(f"{r['id']}: target {tgt} termasuk kunci query terkunci")
            judul, isi = str(df.at[tgt, "Judul"]), str(df.at[tgt, "Content"])
            if judul.lower() in r["pertanyaan"].lower():
                masalah.append(f"{r['id']}: pertanyaan memuat judul artikel")
            salinan = _ngram(_kata(r["pertanyaan"])) & (_ngram(_kata(judul)) | _ngram(_kata(isi)))
            if salinan:
                masalah.append(f"{r['id']}: menyalin 3 kata berurutan dari artikel: {sorted(salinan)[:3]}")
        else:
            _cek_absen(r, teks, indeks, masalah, r["id"])
    for _, r in uji.iterrows():
        if r["pertanyaan"].lower().strip() in teks_terkunci:
            masalah.append(f"{r['id']}: pertanyaan sama dengan salah satu query terkunci")
        _cek_absen(r, teks, indeks, masalah, r["id"])
    return {"masalah": masalah, "ringkasan": {"latihan": jumlah, "uji_luar_korpus": len(uji)}}


def main() -> int:
    hasil = validasi()
    print("Ringkasan:", hasil["ringkasan"])
    if hasil["masalah"]:
        print(f"\n{len(hasil['masalah'])} masalah:")
        for m in hasil["masalah"]:
            print(" -", m)
        return 1
    print("\nSemua pemeriksaan lulus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
