"""Runner RAG generatif (Tahap 9): 23 pertanyaan -> jawaban Ollama -> results/rag_gen_jawaban.csv.

Pertanyaan: 18 query peristiwa + Q31 + Q33 (dinilai di tahap 7) + Q38 sampai Q40 (uji penolakan).
Penilaian H7 diisi penulis di kolom h7_nilai (didukung / sebagian / tidak_didukung).

Perintah (dari root proyek, butuh Ollama aktif dan model E5 di laptop):
  python -m src.rag_generatif_run
"""
import json
import sys

import pandas as pd

from . import eksperimen as ek
from .config import BASE_DIR, DATASET_PATH
from .dense import EmbedderE5
from .dense import IndeksDense
from .hybrid_eval import bangun_indeks
from .rag_generatif import MODEL_OLLAMA, jawab
from .rag import llm_ollama
from .search_engine import SearchEngine

HASIL = BASE_DIR / "results" / "rag_gen_jawaban.csv"
META = BASE_DIR / "results" / "rag_gen_meta.json"
EXTRA_TOPIK = ["Q31", "Q33"]
UJI_PENOLAKAN = ["Q38", "Q39", "Q40"]
KOLOM = ["id", "kelompok", "pertanyaan", "mode", "ditolak", "jumlah_kutipan", "kutipan_valid",
         "teks", "catatan", "sumber_1", "sumber_2", "sumber_3", "sumber_4", "sumber_5",
         "h7_nilai", "h7_catatan"]


def daftar_pertanyaan() -> pd.DataFrame:
    q = ek.muat_query()
    pilih = q[(q["tipe"] == "peristiwa") | (q["query_id"].isin(EXTRA_TOPIK + UJI_PENOLAKAN))].copy()
    pilih["kelompok"] = pilih["query_id"].map(lambda x: "penolakan" if x in UJI_PENOLAKAN
                                                else ("peristiwa" if x.startswith("Q") and x not in EXTRA_TOPIK else "topik"))
    return pilih.rename(columns={"query_id": "id", "query": "pertanyaan"})[["id", "kelompok", "pertanyaan"]]


def jalankan(daftar: pd.DataFrame, engine, indeks, emb, llm) -> pd.DataFrame:
    baris = []
    for _, r in daftar.iterrows():
        h = jawab(r["pertanyaan"], engine, indeks, emb, llm=llm)
        sumber = [s["judul"] for s in h["sumber"]] + [""] * 5
        baris.append({"id": r["id"], "kelompok": r["kelompok"], "pertanyaan": r["pertanyaan"],
                      "mode": h["mode"], "ditolak": h["ditolak"],
                      "jumlah_kutipan": h["kutipan"].get("jumlah_kutipan", 0),
                      "kutipan_valid": h["kutipan"].get("valid", False),
                      "teks": h["teks"], "catatan": h["catatan"],
                      "sumber_1": sumber[0], "sumber_2": sumber[1], "sumber_3": sumber[2],
                      "sumber_4": sumber[3], "sumber_5": sumber[4], "h7_nilai": "", "h7_catatan": ""})
    return pd.DataFrame(baris, columns=KOLOM)


def ringkas(df: pd.DataFrame) -> dict:
    dijawab = df[(df["mode"] == "llm") & (~df["ditolak"].astype(bool))]
    penolakan = df[df["kelompok"] == "penolakan"]
    return {"n_pertanyaan": int(len(df)), "n_dijawab_llm": int(len(dijawab)),
            "h6_kutipan_valid_dari_dijawab": bool(dijawab["kutipan_valid"].astype(bool).all()) if len(dijawab) else None,
            "h8_penolakan_benar_dari_3": int(penolakan["ditolak"].astype(bool).sum()),
            "h8_terpenuhi": bool(penolakan["ditolak"].astype(bool).sum() >= 2),
            "n_mode_gagal": int((df["mode"] == "gagal").sum())}


def main() -> int:
    if not ek.periksa_kunci(verbose=False):
        print("Kunci query bermasalah. Dibatalkan.")
        return 1
    engine = SearchEngine.load_or_build()
    emb = EmbedderE5()
    df_korpus = pd.read_csv(DATASET_PATH)
    indeks = bangun_indeks(emb, df_korpus)
    llm = llm_ollama(MODEL_OLLAMA)
    daftar = daftar_pertanyaan()
    hasil = jalankan(daftar, engine, indeks, emb, llm)
    HASIL.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(HASIL, index=False, encoding="utf-8")
    ring = ringkas(hasil)
    META.write_text(json.dumps({"model": MODEL_OLLAMA, "suhu": 0, "k_konteks": 5, **ring}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"{len(hasil)} pertanyaan selesai -> {HASIL}")
    print(json.dumps(ring, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
