"""Mode pencarian (docs/desain_mode_pencarian.md): persis, dasar (produksi), dan dasar_lindung (E5).

Setiap mode membangun indeks sendiri dengan praproses dokumen dan query yang sama. Mode `dasar`
identik dengan mesin produksi. Mode lain adalah varian untuk dibandingkan dan ditampilkan pengguna.
"""
from functools import lru_cache

import pandas as pd

from .config import DATASET_PATH
from .preprocessing import base_tokens, clean_text, daftar_nama_diri, preprocess, preprocess_config
from .search_engine import SearchEngine
from .tfidf import TfidfModel

MODES = ("dasar", "persis", "dasar_lindung")
LABEL = {"dasar": "Bentuk dasar (bawaan)", "persis": "Kata persis",
         "dasar_lindung": "Bentuk dasar, nama diri dilindungi"}


def normalisasi_mode(mode) -> str:
    return mode if mode in MODES else "dasar"


@lru_cache(maxsize=None)
def bangun_mode(mode: str, dataset_path=str(DATASET_PATH)) -> SearchEngine:
    """Indeks untuk satu mode. Dokumen memakai judul diulang dua kali, seperti SearchEngine.build."""
    mode = normalisasi_mode(mode)
    df = pd.read_csv(dataset_path)
    df["Content"] = df["Content"].fillna("")
    isi_list = df["Content"].tolist()
    lindung = daftar_nama_diri(isi_list) if mode == "dasar_lindung" else frozenset()

    if mode == "dasar":
        praproses = lambda t: preprocess(t)
    elif mode == "persis":
        praproses = lambda t: preprocess_config(t, True, True, False)
    else:
        praproses = lambda t: preprocess_config(t, True, True, True, lindung)

    documents, tokens = [], []
    for i, row in df.iterrows():
        tags = [str(row[c]) for c in ("tag1", "tag2", "tag3", "tag4", "tag5") if pd.notna(row[c])]
        documents.append({"id": int(i), "judul": row["Judul"], "waktu": row["Waktu"], "link": row["Link"],
                          "sumber": row["source"], "tags": tags, "isi": clean_text(row["Content"])})
        tokens.append(praproses(f"{row['Judul']} {row['Judul']} {row['Content']}"))
    return SearchEngine(documents, TfidfModel().fit(tokens), praproses=praproses)
