"""Evaluasi dense dan hybrid (Tahap 9): H5 (hybrid vs E3, 40 query terkunci), RQ7 (dense vs E3),
dan RQ8 (query parafrase, eksploratif). Docs/desain_dense_rag.md.

E3 = mesin produksi (SearchEngine). Dense = IndeksDense. Hybrid = RRF(E3, dense), k = 60.
Perintah (dari root proyek, butuh model E5 di laptop):  python -m src.hybrid_eval
"""
import json
import sys

import numpy as np
import pandas as pd

from . import eksperimen as ek
from .config import BASE_DIR, DATASET_PATH
from .dense import KEDALAMAN_FUSI, EmbedderE5, IndeksDense, rrf
from .metrics import metrik_query
from .preprocessing import clean_text
from .search_engine import SearchEngine

HASIL = BASE_DIR / "results"
INDEX_DIR = BASE_DIR / "data" / "index" / "dense"
QUERIES_SEMANTIK = BASE_DIR / "data" / "queries_semantik.csv"


def teks_dokumen(df: pd.DataFrame) -> list:
    """Teks yang diindeks dense: judul + isi bersih (tanpa noise portal), urutan sama dengan id dokumen."""
    return [f"{j}. {clean_text(c)}" for j, c in zip(df["Judul"].fillna(""), df["Content"].fillna(""))]


def ranking_tiga(engine, indeks, emb, query: str) -> dict:
    e3 = [d for d, _ in engine.ranking_penuh(query)][:KEDALAMAN_FUSI]
    dense = [d for d, _ in indeks.ranking(emb.encode_query([query])[0])]
    hyb = rrf([e3, dense])
    return {"E3": [d for d, _ in engine.ranking_penuh(query)], "DENSE": dense, "HYBRID": hyb}


def evaluasi_set(queries: pd.DataFrame, engine, indeks, emb) -> pd.DataFrame:
    baris = []
    for _, r in queries.iterrows():
        rel = {int(x) for x in str(r["relevan_ids"]).split(";") if x}
        rk = ranking_tiga(engine, indeks, emb, r["query"])
        for nama, ranked in rk.items():
            m = metrik_query(ranked, rel)
            baris.append({"query_id": r["query_id"], "konfigurasi": nama, **m})
    return pd.DataFrame(baris)


def bangun_indeks(emb, df: pd.DataFrame, muat_cache: bool = True) -> IndeksDense:
    if muat_cache and (INDEX_DIR / "chunk_vektor.npy").exists():
        return IndeksDense.muat(INDEX_DIR)
    indeks = IndeksDense.bangun(teks_dokumen(df), emb)
    indeks.simpan(INDEX_DIR)
    return indeks


def jalankan(emb=None) -> dict:
    if not ek.periksa_kunci(verbose=False):
        raise SystemExit("Kunci query 40 bermasalah. Dibatalkan.")
    emb = emb or EmbedderE5()
    engine = SearchEngine.load_or_build()
    df = pd.read_csv(DATASET_PATH)
    indeks = bangun_indeks(emb, df)

    q40 = ek.muat_query()
    ada = q40[q40["tipe"] != "tanpa_jawaban"].reset_index(drop=True)
    pq = evaluasi_set(ada, engine, indeks, emb)
    piv = pq.pivot(index="query_id", columns="konfigurasi", values="AP").sort_index()
    h5 = ek.bootstrap_selisih(piv["HYBRID"].to_numpy(), piv["E3"].to_numpy())
    rq7 = ek.bootstrap_selisih(piv["DENSE"].to_numpy(), piv["E3"].to_numpy())
    keputusan_h5 = bool(h5["ci_bawah"] >= -0.02)

    # RQ8: query parafrase, eksploratif (tanpa ambang kemenangan)
    sem = pd.read_csv(QUERIES_SEMANTIK, dtype=str, keep_default_na=False)
    if not (sem["status_verifikasi"] == "dicek").all():
        raise SystemExit("Query parafrase belum semua berstatus 'dicek'.")
    pq_sem = evaluasi_set(sem, engine, indeks, emb)
    rata_sem = pq_sem.groupby("konfigurasi")["AP"].mean().round(4).to_dict()

    return {"per_query": pq, "parafrase_per_query": pq_sem,
            "meta": {"h5_selisih_hybrid_minus_e3": h5, "h5_terpenuhi": keputusan_h5, "batas_h5": -0.02,
                     "rq7_dense_minus_e3": rq7, "rata_ap_parafrase": rata_sem,
                     "n_query_40": int(len(ada)), "n_parafrase": int(len(sem)),
                     "model": "intfloat/multilingual-e5-small", "k_rrf": 60,
                     "sidik_queries": ek.sidik() if ek.QUERIES_PATH.exists() else None}}


def simpan(h: dict, folder=HASIL) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    h["per_query"].to_csv(folder / "dense_per_query.csv", index=False, encoding="utf-8")
    h["parafrase_per_query"].to_csv(folder / "dense_parafrase_per_query.csv", index=False, encoding="utf-8")
    (folder / "dense_meta.json").write_text(json.dumps(h["meta"], indent=2, default=float), encoding="utf-8")


def main() -> int:
    h = jalankan()
    simpan(h)
    m = h["meta"]
    print("H5 hybrid - E3:", round(m["h5_selisih_hybrid_minus_e3"]["selisih"], 4),
          "CI bawah", round(m["h5_selisih_hybrid_minus_e3"]["ci_bawah"], 4),
          "->", "TERPENUHI" if m["h5_terpenuhi"] else "TIDAK TERPENUHI")
    print("RQ7 dense - E3:", round(m["rq7_dense_minus_e3"]["selisih"], 4))
    print("RQ8 rata AP parafrase:", m["rata_ap_parafrase"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
