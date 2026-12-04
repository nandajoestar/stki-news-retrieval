"""Pemeriksa otomatis untuk query uji (data/queries.csv).

Jalankan dari root proyek:  python -m src.check_queries

Aturan yang diperiksa:
  * struktur kolom, ID unik, dan komposisi jenis query (18 peristiwa, 12 entitas, 7 topik, 3 tanpa jawaban);
  * query peristiwa tidak memuat judul dan tidak menyalin 3 kata berurutan dari judul/isi artikel target;
  * kunci relevansi entitas dan topik cocok dengan aturan otomatisnya (aturan "manual" tidak dicek ulang);
  * query tanpa jawaban benar-benar memakai kata yang tidak ada di korpus.

Format kolom `aturan_relevansi`:
  ada:<kata>      artikel memuat kata (judul atau isi)
  topik:<kata>    kata ada di judul ATAU muncul >= 2 kali di isi
  a+b             semua syarat harus terpenuhi (AND)
  kosong:<kata>   kata tidak boleh ada di korpus (untuk query tanpa jawaban)
  manual          kunci ditentukan manual lewat pembacaan artikel
"""
import re
import sys

import pandas as pd

from .config import BASE_DIR, DATASET_PATH
from .preprocessing import clean_text

QUERIES_PATH = BASE_DIR / "data" / "queries.csv"
KOMPOSISI = {"peristiwa": 18, "entitas": 12, "topik": 7, "tanpa_jawaban": 3}
KOLOM = ["query_id", "tipe", "query", "target_id", "relevan_ids", "n_relevan",
         "aturan_relevansi", "kandidat_tambahan", "status_verifikasi", "catatan"]


def _kata(teks: str) -> list:
    return re.findall(r"\w+", str(teks).lower())


def _ngram(kata: list, n: int = 3) -> set:
    return {" ".join(kata[i:i + n]) for i in range(len(kata) - n + 1)}


def _ids(teks) -> list:
    return [int(x) for x in str(teks).split(";") if str(x).strip()]


def muat_korpus(path=DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["isi"] = df["Content"].fillna("").map(clean_text)
    df["teks"] = df["Judul"].fillna("") + " . " + df["isi"]
    return df


def _cocok(df, kata: str, mode: str):
    pola = re.compile(r"\b" + re.escape(kata.lower()) + r"\b")
    if mode == "ada":
        return df["teks"].str.lower().map(lambda t: bool(pola.search(t)))
    judul = df["Judul"].fillna("").str.lower().map(lambda t: bool(pola.search(t)))
    banyak = df["isi"].str.lower().map(lambda t: len(pola.findall(t)) >= 2)
    return judul | banyak


def kunci_otomatis(aturan: str, df: pd.DataFrame):
    """Hitung himpunan ID relevan dari aturan otomatis; None bila aturan manual/kosong."""
    if aturan in ("manual", ""):
        return None
    if aturan.startswith("kosong:"):
        return set()
    mask = pd.Series(True, index=df.index)
    for syarat in aturan.split("+"):
        mode, kata = syarat.split(":", 1)
        mask &= _cocok(df, kata, mode)
    return set(df.index[mask])


def validasi(queries_path=QUERIES_PATH, dataset_path=DATASET_PATH) -> dict:
    masalah = []
    q = pd.read_csv(queries_path, dtype=str, keep_default_na=False)
    df = muat_korpus(dataset_path)
    n_dok = len(df)

    if list(q.columns) != KOLOM:
        return {"masalah": [f"Kolom harus persis: {KOLOM}"], "ringkasan": {}}
    if q["query_id"].duplicated().any():
        masalah.append("query_id tidak unik")
    if (q["query"].str.strip() == "").any():
        masalah.append("ada query kosong")
    jumlah = q["tipe"].value_counts().to_dict()
    if jumlah != KOMPOSISI:
        masalah.append(f"komposisi jenis query {jumlah}, seharusnya {KOMPOSISI}")

    for _, r in q.iterrows():
        kode = r["query_id"]
        rel = _ids(r["relevan_ids"])
        if any(not 0 <= i < n_dok for i in rel):
            masalah.append(f"{kode}: relevan_ids di luar rentang 0-{n_dok - 1}")
            continue
        if str(len(rel)) != r["n_relevan"]:
            masalah.append(f"{kode}: n_relevan ({r['n_relevan']}) tidak sama dengan jumlah relevan_ids ({len(rel)})")

        if r["tipe"] == "peristiwa":
            if r["target_id"] == "" or not 0 <= int(r["target_id"]) < n_dok:
                masalah.append(f"{kode}: target_id tidak valid")
                continue
            tgt = int(r["target_id"])
            if tgt not in rel:
                masalah.append(f"{kode}: target_id harus ada di relevan_ids")
            judul, isi = str(df.at[tgt, "Judul"]), str(df.at[tgt, "Content"])
            if judul.lower() in r["query"].lower():
                masalah.append(f"{kode}: query memuat judul artikel target")
            salinan = _ngram(_kata(r["query"])) & (_ngram(_kata(judul)) | _ngram(_kata(isi)))
            if salinan:
                masalah.append(f"{kode}: query menyalin 3 kata berurutan dari artikel target: {sorted(salinan)[:3]}")

        elif r["tipe"] == "entitas":
            if not rel:
                masalah.append(f"{kode}: kunci relevansi entitas kosong")

        elif r["tipe"] == "tanpa_jawaban":
            if rel:
                masalah.append(f"{kode}: query tanpa jawaban tidak boleh punya relevan_ids")
            if not r["aturan_relevansi"].startswith("kosong:"):
                masalah.append(f"{kode}: aturan harus berbentuk kosong:<kata>")
            else:
                for kata in r["aturan_relevansi"].split(":", 1)[1].split("+"):
                    n = int(_cocok(df, kata, "ada").sum())
                    if n:
                        masalah.append(f"{kode}: kata '{kata}' ternyata ada di {n} artikel")

        if r["tipe"] in ("entitas", "topik"):
            otomatis = kunci_otomatis(r["aturan_relevansi"], df)
            if otomatis is not None and otomatis != set(rel):
                masalah.append(f"{kode}: relevan_ids tidak cocok dengan aturan '{r['aturan_relevansi']}' "
                               f"(aturan menghasilkan {len(otomatis)}, tertulis {len(rel)}). "
                               f"Jika diedit manual, ubah aturan menjadi 'manual'.")

    ringkasan = {"jumlah_query": len(q), "per_tipe": jumlah,
                 "status": q["status_verifikasi"].value_counts().to_dict()}
    return {"masalah": masalah, "ringkasan": ringkasan}


def main() -> int:
    hasil = validasi()
    print("Ringkasan:", hasil["ringkasan"])
    if hasil["masalah"]:
        print(f"\n{len(hasil['masalah'])} masalah ditemukan:")
        for m in hasil["masalah"]:
            print(" -", m)
        return 1
    print("\nSemua pemeriksaan lulus.")
    if hasil["ringkasan"]["status"].get("draf"):
        print(f"Peringatan: {hasil['ringkasan']['status']['draf']} query masih berstatus 'draf' "
              "(ubah menjadi 'dicek' setelah diperiksa manual).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
