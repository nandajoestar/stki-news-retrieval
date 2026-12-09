"""Analisis lanjutan Tahap 6 (POST-HOC dan EKSPLORATIF).

Varian E5 = model penuh E3 + nama diri dilindungi dari stemming. Varian ini dirancang SETELAH melihat
hasil Tahap 5 (RQ3), jadi hasilnya tidak boleh menggantikan hasil pra-rancangan. Aturannya ditetapkan
sebelum dijalankan dan tidak disetel: daftar nama diri diambil dari ISI ARTIKEL (bukan dari query)
dengan min_muncul = 3 dan rasio kapital = 0,9. Lihat docs/analisis_lanjutan.md.

Jalankan dari root proyek:  python -m src.eksperimen_lanjutan
"""
import json
import sys

import pandas as pd

from . import eksperimen as ek
from .config import BASE_DIR, DATASET_PATH
from .metrics import NAMA_METRIK
from .preprocessing import _stem, daftar_nama_diri, preprocess_config
from .tfidf import TfidfModel

MIN_MUNCUL, RASIO = 3, 0.9      # ditetapkan sebelum dijalankan, tidak disetel
HASIL_DIR = BASE_DIR / "results"


class SistemLindung:
    """TF-IDF dengan praproses penuh, judul diulang w kali, dan kata dalam `lindungi` tidak di-stem."""

    def __init__(self, korpus: pd.DataFrame, lindungi, w: int = 2):
        self.lindungi = frozenset(lindungi)
        judul, isi = korpus["Judul"].fillna("").tolist(), korpus["Content"].fillna("").tolist()
        docs = [preprocess_config(" ".join([j] * w + [c]), True, True, True, self.lindungi)
                for j, c in zip(judul, isi)]
        self.model = TfidfModel().fit(docs)

    def cari(self, query: str) -> list:
        qv = self.model.transform_query(preprocess_config(query, True, True, True, self.lindungi))
        return ek._ranking(self.model.cosine_scores(qv) if qv else {})


def jalankan_lanjutan(queries: pd.DataFrame, korpus: pd.DataFrame, n_boot: int = ek.N_BOOTSTRAP) -> dict:
    ada = queries[queries["tipe"] != "tanpa_jawaban"].reset_index(drop=True)
    kt = ek.KorpusToken(korpus)
    lindung = daftar_nama_diri(korpus["Content"].fillna(""), MIN_MUNCUL, RASIO)
    berubah = sorted(k for k in lindung if _stem(k) != k)

    sistem = {
        "E0": ek.Sistem(kt, "tfidf", clean=False, stop=False, stem=False, w=1, tf="log"),
        "E3": ek.Sistem(kt, "tfidf", clean=True, stop=True, stem=True, w=2, tf="log"),
        "E4c_tanpa_stemming": ek.Sistem(kt, "tfidf", clean=True, stop=True, stem=False, w=2, tf="log"),
        "E5_lindungi_nama": SistemLindung(korpus, lindung),
    }
    pq = pd.concat([ek.evaluasi(s, ada, nama) for nama, s in sistem.items()], ignore_index=True)

    def vek(n):
        return pq[pq["konfigurasi"] == n].set_index("query_id").sort_index()

    perbandingan = pd.DataFrame([ek._perbandingan(f"E5 vs {n}", vek("E5_lindungi_nama"), vek(n))
                                 for n in ["E3", "E4c_tanpa_stemming", "E0"]])
    ringkas = pq.groupby("konfigurasi")[NAMA_METRIK].mean().reset_index()
    per_tipe = pq.groupby(["konfigurasi", "tipe"])[NAMA_METRIK].mean().reset_index()
    wide = pq.pivot(index="query_id", columns="konfigurasi", values="AP")
    wide["tipe"] = ada.set_index("query_id").loc[wide.index, "tipe"]
    wide["query"] = ada.set_index("query_id").loc[wide.index, "query"]
    wide["delta_E5_vs_E3"] = wide["E5_lindungi_nama"] - wide["E3"]
    dampak = wide[wide["delta_E5_vs_E3"].abs() > 1e-9].reset_index()
    daftar = pd.DataFrame({"kata": berubah, "stem": [_stem(k) for k in berubah]})
    return {"lanjutan_per_query": pq, "lanjutan_ringkasan": ringkas, "lanjutan_per_tipe": per_tipe,
            "lanjutan_perbandingan": perbandingan, "lanjutan_dampak_query": dampak,
            "lanjutan_daftar_lindung": daftar,
            "meta_lanjutan": {"min_muncul": MIN_MUNCUL, "rasio": RASIO, "n_kata_dilindungi": len(lindung),
                              "n_dilindungi_yang_berubah_bila_di_stem": len(berubah),
                              "sidik_queries": ek.sidik() if ek.QUERIES_PATH.exists() else None}}


def simpan(hasil: dict, folder=HASIL_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for nama, isi in hasil.items():
        if nama.startswith("meta"):
            (folder / f"{nama}.json").write_text(json.dumps(isi, indent=2), encoding="utf-8")
        else:
            isi.to_csv(folder / f"{nama}.csv", index=False, encoding="utf-8")


def main() -> int:
    if not ek.periksa_kunci(verbose=False):
        print("Dibatalkan: kunci query bermasalah (jalankan python -m src.eksperimen --cek-kunci).")
        return 1
    hasil = jalankan_lanjutan(ek.muat_query(), pd.read_csv(DATASET_PATH))
    simpan(hasil)
    print(f"Dilindungi: {hasil['meta_lanjutan']['n_kata_dilindungi']} kata "
          f"({hasil['meta_lanjutan']['n_dilindungi_yang_berubah_bila_di_stem']} akan berubah bila di-stem).")
    print(hasil["lanjutan_perbandingan"][["perbandingan", "rata_a", "rata_b", "selisih", "ci_bawah", "ci_atas"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
