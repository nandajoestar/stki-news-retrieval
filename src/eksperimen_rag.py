"""Kalibrasi dan evaluasi RAG ekstraktif (Tahap 7).

Rancangan lengkap ada di docs/desain_rag.md dan harus di-commit SEBELUM evaluasi dijalankan.

Perintah (dari root proyek):
  python -m src.eksperimen_rag --kalibrasi   tentukan ambang dari kueri latihan, simpan data/rag_ambang.json
  python -m src.eksperimen_rag --cek         periksa kunci data, ambang, dan berkas uji
  python -m src.eksperimen_rag               evaluasi penuh pada kueri uji, hasil ke results/rag_*.csv
"""
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from . import eksperimen as ek
from .check_rag_data import LATIHAN_PATH, UJI_PATH, validasi
from .config import BASE_DIR
from .rag import AMBANG_PATH, SINYAL, SINYAL_UTAMA, TanyaBerita, periksa_kutipan, zona
from .search_engine import SearchEngine

HASIL_DIR = BASE_DIR / "results"
SIDIK_UJI = "16917b56894d9a9def373e0761a8a2db355b42382f6476a94d3ea3bfcc880ca5"        # SHA-256 data/rag_uji_luar_korpus.csv (akhir baris dinormalkan)
NILAI_TAMBAHAN = ["Q31", "Q33"]             # dua query topik yang ikut dinilai manual bersama 18 query peristiwa
ATURAN = ("t_lo = nilai terkecil sinyal pada kueri latihan 'jawab' (dibulatkan ke bawah 2 desimal); "
          "t_hi = nilai terbesar pada kueri latihan 'luar_korpus' (dibulatkan ke atas 2 desimal). "
          "Jika keduanya terpisah bersih, satu ambang di tengah (tanpa zona ragu). "
          "Zona: kurang (< t_lo) ditolak; ragu (t_lo sampai t_hi) dijawab dengan peringatan; cukup (> t_hi).")


def tentukan_ambang(nilai_jawab, nilai_luar) -> dict:
    lo, hi = float(min(nilai_jawab)), float(max(nilai_luar))
    if hi < lo:
        t = round((hi + lo) / 2, 4)
        return {"t_lo": t, "t_hi": t, "terpisah": True}
    return {"t_lo": math.floor(lo * 100) / 100, "t_hi": math.ceil(hi * 100) / 100, "terpisah": False}


def auc(positif, negatif) -> float:
    """Peluang nilai sinyal kueri berjawaban lebih tinggi dari kueri luar korpus (seri dihitung setengah)."""
    p, n = np.asarray(positif, float), np.asarray(negatif, float)
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in p for y in n]))


def tabel_sinyal(engine, pertanyaan: list) -> pd.DataFrame:
    tb = TanyaBerita(engine, ambang={})
    return pd.DataFrame([tb.hitung_sinyal(q)[0] for q in pertanyaan])


def kalibrasi(engine, dev: pd.DataFrame):
    sig = tabel_sinyal(engine, dev["pertanyaan"].tolist())
    sig.insert(0, "id", dev["id"].values)
    sig.insert(1, "tipe", dev["tipe"].values)
    ambang = {s: tentukan_ambang(sig.loc[sig.tipe == "jawab", s], sig.loc[sig.tipe == "luar_korpus", s]) for s in SINYAL}
    return {"sidik_latihan": ek.sidik(LATIHAN_PATH) if LATIHAN_PATH.exists() else None, "aturan": ATURAN,
            "sinyal": ambang, "nilai_latihan": sig.round(4).to_dict("records")}, sig


def evaluasi(engine, queries: pd.DataFrame, uji: pd.DataFrame, ambang: dict) -> dict:
    ada = queries[queries["tipe"] != "tanpa_jawaban"]
    tj = queries[queries["tipe"] == "tanpa_jawaban"]
    daftar = ([(r.query_id, "jawab", "queries.csv", r.query) for r in ada.itertuples()]
              + [(r.query_id, "luar_korpus", "queries.csv", r.query) for r in tj.itertuples()]
              + [(r.id, "luar_korpus", "rag_uji_luar_korpus.csv", r.pertanyaan) for r in uji.itertuples()])
    tb = TanyaBerita(engine, ambang=ambang)
    tipe_q = queries.set_index("query_id")["tipe"].to_dict()
    kunci = queries.set_index("query_id")["relevan_ids"].to_dict()
    baris, jawaban, waktu = [], [], []
    for id_, kel, asal, q in daftar:
        sinyal, _, ranking = tb.hitung_sinyal(q)
        row = {"id": id_, "kelompok": kel, "asal": asal, "pertanyaan": q, **sinyal}
        for s in SINYAL:
            a = ambang["sinyal"][s]
            row[f"zona_{s}"] = zona(sinyal[s], a["t_lo"], a["t_hi"])
        h = tb.jawab(q)
        waktu.append(h.waktu_ms)
        cek = periksa_kutipan(h, engine) if not h.ditolak else {"valid": True, "masalah": []}
        rel = {int(x) for x in str(kunci.get(id_, "")).split(";") if x}
        row["target_di_top3"] = (bool(rel & {d for d, _ in ranking[:3]}) if rel and tipe_q.get(id_) == "peristiwa" else np.nan)
        baris.append(row)
        jawaban.append({"id": id_, "kelompok": kel, "pertanyaan": q, "zona": h.zona, "ditolak": h.ditolak,
                        "jawaban": " | ".join(f"[{b['nomor']}] {b['kalimat']}" for b in h.jawaban),
                        "sumber_1": h.sumber[0]["judul"] if h.sumber else "", "kutipan_valid": cek["valid"],
                        "waktu_ms": round(h.waktu_ms, 2)})
    sinyal_df, jawab_df = pd.DataFrame(baris), pd.DataFrame(jawaban)

    ringkas = []
    for s in SINYAL:
        j = sinyal_df[sinyal_df.kelompok == "jawab"]
        l = sinyal_df[sinyal_df.kelompok == "luar_korpus"]
        z = f"zona_{s}"
        ringkas.append({"sinyal": s, "n_jawab": len(j), "n_luar": len(l),
                        "penolakan_keliru": int((j[z] == "kurang").sum()), "ragu_pada_jawab": int((j[z] == "ragu").sum()),
                        "penolakan_benar_ketat": int((l[z] == "kurang").sum()),
                        "penolakan_benar_longgar": int(l[z].isin(["kurang", "ragu"]).sum()),
                        "auc": auc(j[s], l[s])})
    ringkas = pd.DataFrame(ringkas)

    pilih = [i for i in queries.loc[queries.tipe == "peristiwa", "query_id"]] + NILAI_TAMBAHAN
    manual = jawab_df[jawab_df.id.isin(pilih)].copy()
    manual["kalimat_utama"] = manual["jawaban"].str.split(" \\| ").str[0].fillna("")
    manual.loc[manual.ditolak, "kalimat_utama"] = "(DITOLAK oleh gerbang)"
    manual = manual[["id", "pertanyaan", "zona", "kalimat_utama", "sumber_1"]].assign(nilai="", catatan="")

    u = ringkas[ringkas.sinyal == SINYAL_UTAMA].iloc[0]
    dijawab = jawab_df[~jawab_df.ditolak]
    hipotesis = {"H1_penolakan_keliru_maks_3_dari_37": bool(u.penolakan_keliru <= 3),
                 "H2_penolakan_benar_ketat_min_9_dari_15": bool(u.penolakan_benar_ketat >= 9),
                 "H3_kutipan_valid_100_persen": bool(dijawab["kutipan_valid"].all()),
                 "H4_nilai_manual": "menunggu penilaian manual"}
    meta = {"sinyal_utama": SINYAL_UTAMA, "ambang": ambang["sinyal"], "hipotesis": hipotesis,
            "latensi_ms": {"rata": round(float(np.mean(waktu)), 2), "p95": round(float(np.percentile(waktu, 95)), 2)},
            "n_dijawab": int(len(dijawab)), "n_ditolak": int(jawab_df.ditolak.sum())}
    return {"rag_sinyal_uji": sinyal_df, "rag_ringkasan": ringkas, "rag_jawaban": jawab_df,
            "rag_penilaian_manual": manual, "meta_rag": meta}


def simpan(hasil: dict, folder=HASIL_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for nama, isi in hasil.items():
        if nama.startswith("meta"):
            (folder / f"{nama}.json").write_text(json.dumps(isi, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            isi.to_csv(folder / f"{nama}.csv", index=False, encoding="utf-8")


def periksa_siap(verbose=True) -> bool:
    masalah = []
    if not ek.periksa_kunci(verbose=False):
        masalah.append("kunci queries.csv bermasalah (python -m src.eksperimen --cek-kunci)")
    if not AMBANG_PATH.exists():
        masalah.append("data/rag_ambang.json belum ada (jalankan --kalibrasi)")
    else:
        a = json.loads(AMBANG_PATH.read_text(encoding="utf-8"))
        if a.get("sidik_latihan") != ek.sidik(LATIHAN_PATH):
            masalah.append("rag_latihan.csv berubah sejak kalibrasi")
    if ek.sidik(UJI_PATH) != SIDIK_UJI:
        masalah.append("rag_uji_luar_korpus.csv tidak cocok dengan versi yang dikunci")
    hv = validasi()
    masalah += [f"data: {m}" for m in hv["masalah"]]
    if verbose:
        print("Kunci data RAG:", "COCOK" if not masalah else "BERMASALAH\n - " + "\n - ".join(masalah))
    return not masalah


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--kalibrasi" in argv:
        dev = pd.read_csv(LATIHAN_PATH, dtype=str, keep_default_na=False)
        ambang, sig = kalibrasi(SearchEngine.load_or_build(), dev)
        AMBANG_PATH.write_text(json.dumps(ambang, indent=2, ensure_ascii=False), encoding="utf-8")
        print(sig.round(3).to_string(index=False)); print(json.dumps(ambang["sinyal"], indent=2))
        print("Disimpan:", AMBANG_PATH)
        return 0
    if "--cek" in argv:
        return 0 if periksa_siap() else 1
    if not periksa_siap():
        print("\nEvaluasi dibatalkan.")
        return 1
    hasil = evaluasi(SearchEngine.load_or_build(), ek.muat_query(),
                     pd.read_csv(UJI_PATH, dtype=str, keep_default_na=False),
                     json.loads(AMBANG_PATH.read_text(encoding="utf-8")))
    simpan(hasil)
    print(hasil["rag_ringkasan"].round(3).to_string(index=False)); print(json.dumps(hasil["meta_rag"]["hipotesis"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
