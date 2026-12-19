"""Pembanding tahap 7 yang dijanjikan di docs/desain_rag.md bagian 6 (EKSPLORATIF, tanpa ambang).

Membaca results/rag_sinyal_uji.csv dan results/meta_rag.json hasil `python -m src.eksperimen_rag`,
lalu menulis results/rag_pembanding.csv. Tidak mengubah ambang, H1-H4, atau data.

Perintah (dari root proyek):  python -m src.rag_pembanding
"""
import json
import sys

import pandas as pd

from .config import BASE_DIR

R = BASE_DIR / "results"
SINYAL_UTAMA = "cakupan_berbobot"


def hitung(sinyal: pd.DataFrame, meta: dict) -> pd.DataFrame:
    jawab = sinyal[sinyal.kelompok == "jawab"]
    luar = sinyal[sinyal.kelompok == "luar_korpus"]
    baris = []
    for s in ["cakupan_berbobot", "cakupan", "skor_top1"]:
        z = f"zona_{s}"
        baris.append({"kategori": "gerbang", "metrik": f"AUC {s}", "nilai": round(float(
            ((jawab[s].values[:, None] > luar[s].values[None, :]).sum()
             + 0.5 * (jawab[s].values[:, None] == luar[s].values[None, :]).sum()) / (len(jawab) * len(luar))), 4),
            "catatan": "peluang sinyal pertanyaan berjawaban lebih tinggi dari luar korpus"})
        baris.append({"kategori": "gerbang", "metrik": f"penolakan benar longgar {s}",
                      "nilai": f"{int(luar[z].isin(['kurang', 'ragu']).sum())} dari {len(luar)}",
                      "catatan": "zona kurang atau ragu"})
    baris.append({"kategori": "tanpa gerbang", "metrik": "penolakan benar",
                  "nilai": f"0 dari {len(luar)}",
                  "catatan": "selalu menjawab; nol secara definisi, hanya sebagai pembanding"})
    baris.append({"kategori": "tanpa gerbang", "metrik": "pertanyaan berjawaban dijawab",
                  "nilai": f"{len(jawab)} dari {len(jawab)}", "catatan": "pembanding untuk penolakan keliru"})
    pe = jawab.dropna(subset=["target_di_top3"])
    baris.append({"kategori": "retrieval", "metrik": "artikel target di 3 teratas (query peristiwa)",
                  "nilai": f"{int(pe.target_di_top3.astype(bool).sum())} dari {len(pe)}",
                  "catatan": "dihitung dari ranking gabungan 5 artikel teratas"})
    lat = meta["latensi_ms"]
    baris.append({"kategori": "waktu", "metrik": "latensi per pertanyaan (ms)",
                  "nilai": f"rata {lat['rata']}, p95 {lat['p95']}",
                  "catatan": "mode ekstraktif, tanpa LLM, pada laptop pengembang"})
    return pd.DataFrame(baris)


def main() -> int:
    sinyal = pd.read_csv(R / "rag_sinyal_uji.csv")
    meta = json.loads((R / "meta_rag.json").read_text(encoding="utf-8"))
    tabel = hitung(sinyal, meta)
    tabel.to_csv(R / "rag_pembanding.csv", index=False, encoding="utf-8")
    print(tabel.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
