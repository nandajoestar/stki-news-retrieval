"""Eksperimen Tahap 5: perbandingan konfigurasi pencarian pada query uji yang terkunci.

Rancangan lengkap (konfigurasi, parameter, perbandingan utama, kriteria) ada di
docs/desain_eksperimen.md dan harus di-commit SEBELUM modul ini dijalankan pada data/queries.csv.

Perintah (dari root proyek):
  python -m src.eksperimen --cek-kunci      periksa sidik jari queries.csv dan berkas lipatan
  python -m src.eksperimen --buat-lipatan   buat data/query_folds.csv (deterministik)
  python -m src.eksperimen                  jalankan eksperimen penuh, hasil ke folder results/
"""
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from .bm25 import Bm25Model
from .config import BASE_DIR, DATASET_PATH
from .metrics import NAMA_METRIK, metrik_query
from .preprocessing import preprocess_config, warm_stem_cache
from .tfidf import TfidfModel

QUERIES_PATH = BASE_DIR / "data" / "queries.csv"
FOLDS_PATH = BASE_DIR / "data" / "query_folds.csv"
HASIL_DIR = BASE_DIR / "results"

SEED = 42
N_LIPATAN = 5
N_BOOTSTRAP = 10000
SIDIK_QUERIES = "70f3fa87206a7488a24fc909b33ad9b9eff038e6eedaceee6c8f485fe5e32256"   # SHA-256 queries.csv (akhir baris dinormalkan ke LF)

# ---- konfigurasi yang dirancang sebelum eksperimen (lihat docs/desain_eksperimen.md)
KONFIG_TETAP = {
    "E0": dict(clean=False, stop=False, stem=False, w=1, tf="log"),   # baseline: token mentah
    "E1": dict(clean=True, stop=True, stem=False, w=1, tf="log"),     # + cleaning + stopword
    "E2": dict(clean=True, stop=True, stem=True, w=1, tf="log"),      # + stemming
    "E3": dict(clean=True, stop=True, stem=True, w=2, tf="log"),      # + judul dua kali (model penuh)
    "E4a_tanpa_cleaning": dict(clean=False, stop=True, stem=True, w=2, tf="log"),
    "E4b_tanpa_stopword": dict(clean=True, stop=False, stem=True, w=2, tf="log"),
    "E4c_tanpa_stemming": dict(clean=True, stop=True, stem=False, w=2, tf="log"),
}
GRID_TFIDF = [dict(w=w, tf=tf) for w in (1, 2, 3) for tf in ("log", "raw")]
GRID_BM25 = [dict(k1=k1, b=b) for k1 in (1.2, 1.5, 2.0) for b in (0.5, 0.75, 1.0)]
BM25_BAKU = dict(k1=1.2, b=0.75)
BM25_W = 2                       # bobot judul pada BM25 (tetap)
PRAPROSES_PENUH = dict(clean=True, stop=True, stem=True)


# ====================== kunci query dan lipatan ======================
def sidik(path=QUERIES_PATH) -> str:
    data = open(path, "rb").read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def buat_lipatan(queries: pd.DataFrame, seed: int = SEED, n: int = N_LIPATAN) -> pd.DataFrame:
    """Lipatan validasi silang berstrata per jenis query. Query tanpa jawaban diberi lipatan 0."""
    rng = np.random.default_rng(seed)
    baris, hitung = [], 0
    for tipe in sorted(queries.loc[queries["tipe"] != "tanpa_jawaban", "tipe"].unique()):
        ids = sorted(queries.loc[queries["tipe"] == tipe, "query_id"])
        for qid in rng.permutation(ids):
            baris.append({"query_id": qid, "tipe": tipe, "lipatan": hitung % n + 1})
            hitung += 1
    for qid in sorted(queries.loc[queries["tipe"] == "tanpa_jawaban", "query_id"]):
        baris.append({"query_id": qid, "tipe": "tanpa_jawaban", "lipatan": 0})
    return pd.DataFrame(baris).sort_values("query_id").reset_index(drop=True)


def muat_query(path=QUERIES_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def periksa_kunci(verbose=True) -> bool:
    """True bila queries.csv utuh (sidik cocok), semua query berstatus 'dicek', dan lipatan konsisten."""
    q = muat_query()
    masalah = []
    if sidik() != SIDIK_QUERIES:
        masalah.append("sidik queries.csv tidak cocok dengan versi yang dikunci")
    if not (q["status_verifikasi"] == "dicek").all():
        masalah.append("ada query yang belum berstatus 'dicek'")
    if not FOLDS_PATH.exists():
        masalah.append("data/query_folds.csv belum ada")
    else:
        f = pd.read_csv(FOLDS_PATH, dtype={"query_id": str})
        if not f.equals(buat_lipatan(q)):
            masalah.append("data/query_folds.csv tidak sama dengan hasil buat_lipatan (seed 42)")
    if verbose:
        print("Sidik queries.csv:", sidik())
        print("Kunci query: COCOK" if not masalah else "Kunci query: BERMASALAH\n - " + "\n - ".join(masalah))
    return not masalah


# ====================== token dan model ======================
class KorpusToken:
    """Membuat token tiap dokumen sesuai konfigurasi, meniru SearchEngine.build:
    teks = judul diulang w kali + isi, lalu diproses utuh."""

    def __init__(self, korpus: pd.DataFrame):
        self.judul = korpus["Judul"].fillna("").tolist()
        self.isi = korpus["Content"].fillna("").tolist()
        self._cache = {}

    def token(self, clean, stop, stem, w):
        kunci = (clean, stop, stem, w)
        if kunci not in self._cache:
            if stem:   # stemming kata unik sekali (paralel + cache) sebelum dipakai
                mentah = [preprocess_config(" ".join([j] * w + [c]), clean, stop, False)
                          for j, c in zip(self.judul, self.isi)]
                warm_stem_cache({t for d in mentah for t in d}, verbose=False)
            self._cache[kunci] = [preprocess_config(" ".join([j] * w + [c]), clean, stop, stem)
                                  for j, c in zip(self.judul, self.isi)]
        return self._cache[kunci]


def _ranking(skor: dict) -> list:
    return sorted(skor.items(), key=lambda x: (-x[1], x[0]))


class Sistem:
    """Satu konfigurasi siap pakai: praproses query + model + ranking."""

    def __init__(self, korpus_token: KorpusToken, model: str, clean, stop, stem, w, **param):
        self.flags = (clean, stop, stem)
        docs = korpus_token.token(clean, stop, stem, w)
        if model == "tfidf":
            self.model = TfidfModel(tf=param.get("tf", "log")).fit(docs)
        else:
            self.model = Bm25Model(param["k1"], param["b"]).fit(docs)
        self.jenis = model

    def cari(self, query: str) -> list:
        tokens = preprocess_config(query, *self.flags)
        if self.jenis == "tfidf":
            qv = self.model.transform_query(tokens)
            skor = self.model.cosine_scores(qv) if qv else {}
        else:
            skor = self.model.skor(tokens)
        return _ranking(skor)


def evaluasi(sistem: Sistem, queries: pd.DataFrame, nama: str) -> pd.DataFrame:
    baris = []
    for _, r in queries.iterrows():
        hasil = sistem.cari(r["query"])
        ranked = [d for d, _ in hasil]
        rel = {int(x) for x in r["relevan_ids"].split(";") if x}
        m = metrik_query(ranked, rel) if rel else {k: np.nan for k in NAMA_METRIK}
        baris.append({"konfigurasi": nama, "query_id": r["query_id"], "tipe": r["tipe"], **m,
                      "n_hasil": len(hasil), "skor_teratas": hasil[0][1] if hasil else 0.0})
    return pd.DataFrame(baris)


# ====================== validasi silang ======================
def validasi_silang(per_query: pd.DataFrame, grid_nama: list, folds: pd.DataFrame, metrik="AP"):
    """Pilih parameter pada lipatan latih, ukur pada lipatan uji.
    per_query: hasil evaluasi semua konfigurasi grid pada query yang punya jawaban.
    Return (metrik per query pada lipatan uji, tabel pilihan per lipatan)."""
    peta = folds.set_index("query_id")["lipatan"].to_dict()
    data = per_query[per_query["konfigurasi"].isin(grid_nama)].copy()
    data["lipatan"] = data["query_id"].map(peta)
    hasil, pilihan = [], []
    for k in sorted(l for l in set(peta.values()) if l > 0):
        latih = data[data["lipatan"] != k]
        rata = latih.groupby("konfigurasi")[metrik].mean().reindex(grid_nama)   # urutan grid = aturan seri
        terbaik = rata.idxmax()
        pilihan.append({"lipatan": k, "parameter_terpilih": terbaik, f"{metrik}_latih": rata[terbaik]})
        uji = data[(data["lipatan"] == k) & (data["konfigurasi"] == terbaik)].copy()
        uji["parameter_terpilih"] = terbaik
        hasil.append(uji)
    return pd.concat(hasil).drop(columns="lipatan"), pd.DataFrame(pilihan)


# ====================== statistik ======================
def bootstrap_selisih(a, b, n=N_BOOTSTRAP, seed=SEED) -> dict:
    """Selisih rata-rata berpasangan (a - b) per query dengan selang kepercayaan 95% bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    rata = d[idx].mean(axis=1)
    rel = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) / b[idx].mean(axis=1)
    return {"selisih": d.mean(), "ci_bawah": np.percentile(rata, 2.5), "ci_atas": np.percentile(rata, 97.5),
            "relatif": (a.mean() - b.mean()) / b.mean() if b.mean() else np.nan,
            "relatif_ci_bawah": np.nanpercentile(rel, 2.5), "relatif_ci_atas": np.nanpercentile(rel, 97.5),
            "menang": int((d > 1e-12).sum()), "kalah": int((d < -1e-12).sum()), "seri": int((np.abs(d) <= 1e-12).sum())}


def wilcoxon_p(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvals: list) -> list:
    """Koreksi Holm-Bonferroni; mengembalikan p-value terkoreksi dengan urutan semula."""
    m = len(pvals)
    urut = sorted(range(m), key=lambda i: pvals[i])
    hasil, maks = [0.0] * m, 0.0
    for rank, i in enumerate(urut):
        maks = max(maks, min(1.0, (m - rank) * pvals[i]))
        hasil[i] = maks
    return hasil


def _perbandingan(nama, a, b, kolom="AP") -> dict:
    va, vb = a[kolom].to_numpy(), b[kolom].to_numpy()
    return {"perbandingan": nama, "metrik": kolom, "rata_a": va.mean(), "rata_b": vb.mean(),
            **bootstrap_selisih(va, vb), "p_wilcoxon": wilcoxon_p(va, vb)}


# ====================== eksperimen penuh ======================
def jalankan(queries: pd.DataFrame, folds: pd.DataFrame, korpus: pd.DataFrame, n_boot=N_BOOTSTRAP) -> dict:
    mulai = time.time()
    kt = KorpusToken(korpus)
    ada = queries[queries["tipe"] != "tanpa_jawaban"].reset_index(drop=True)
    semua = []

    def jalan(nama, model, **param):
        s = Sistem(kt, model, **param)
        semua.append(evaluasi(s, queries, nama))

    for nama, k in KONFIG_TETAP.items():
        jalan(nama, "tfidf", clean=k["clean"], stop=k["stop"], stem=k["stem"], w=k["w"], tf=k["tf"])
    nama_tfidf = []
    for g in GRID_TFIDF:
        nama_tfidf.append(f"TFIDF_w{g['w']}_{g['tf']}")
        jalan(nama_tfidf[-1], "tfidf", w=g["w"], tf=g["tf"], **PRAPROSES_PENUH)
    nama_bm25 = []
    for g in GRID_BM25:
        nama_bm25.append(f"BM25_k{g['k1']}_b{g['b']}")
        jalan(nama_bm25[-1], "bm25", w=BM25_W, k1=g["k1"], b=g["b"], **PRAPROSES_PENUH)

    per_query = pd.concat(semua, ignore_index=True)
    ada_pq = per_query[per_query["tipe"] != "tanpa_jawaban"]

    # validasi silang untuk TF-IDF dan BM25
    cv_tfidf, pil_tfidf = validasi_silang(ada_pq, nama_tfidf, folds)
    cv_bm25, pil_bm25 = validasi_silang(ada_pq, nama_bm25, folds)
    cv_tfidf["konfigurasi"], cv_bm25["konfigurasi"] = "TFIDF_CV", "BM25_CV"
    baku = ada_pq[ada_pq["konfigurasi"] == f"BM25_k{BM25_BAKU['k1']}_b{BM25_BAKU['b']}"].copy()
    baku["konfigurasi"] = "BM25_BAKU"
    pil_tfidf["keluarga"], pil_bm25["keluarga"] = "TFIDF", "BM25"
    per_query_cv = pd.concat([ada_pq, cv_tfidf, cv_bm25, baku], ignore_index=True)

    def vek(nama):
        return per_query_cv[per_query_cv["konfigurasi"] == nama].set_index("query_id").sort_index()

    # perbandingan utama (ditetapkan sebelum eksperimen) dan koreksi Holm
    p1 = _perbandingan("P1: E3 (model penuh) vs E0 (baseline)", vek("E3"), vek("E0"))
    p2 = _perbandingan("P2: TFIDF_CV vs BM25_CV", vek("TFIDF_CV"), vek("BM25_CV"))
    padj = holm([p1["p_wilcoxon"], p2["p_wilcoxon"]])
    p1["p_holm"], p2["p_holm"] = padj
    p1["kriteria_terpenuhi"] = bool(p1["relatif"] >= 0.10 and p1["p_holm"] < 0.05)
    p2["kriteria_terpenuhi"] = np.nan
    utama = pd.DataFrame([p1, p2])

    # ringkasan, ablation, perbandingan lain (eksploratif)
    ringkas = per_query_cv.groupby("konfigurasi")[NAMA_METRIK].mean()
    ringkas["n_query"] = per_query_cv.groupby("konfigurasi").size()
    per_tipe = per_query_cv.groupby(["konfigurasi", "tipe"])[NAMA_METRIK].mean()
    ablation = pd.DataFrame([_perbandingan(f"{n} vs E3", vek(n), vek("E3"))
                             for n in ["E4a_tanpa_cleaning", "E4b_tanpa_stopword", "E4c_tanpa_stemming", "E2"]])
    bertahap = pd.DataFrame([_perbandingan(f"{b} vs {a}", vek(b), vek(a))
                             for a, b in [("E0", "E1"), ("E1", "E2"), ("E2", "E3")]])

    # RQ3: efek stemming pada nama diri yang berubah vs kontrol (E3 - E4c per query)
    ent = queries[queries["tipe"] == "entitas"].set_index("query_id")
    kelompok = ent["catatan"].map(lambda c: "berubah" if str(c).startswith("stem berubah") else "kontrol")
    delta = (vek("E3")["AP"] - vek("E4c_tanpa_stemming")["AP"]).reindex(ent.index)
    rq3 = pd.DataFrame({"kelompok": kelompok, "query": ent["query"], "delta_AP_stemming": delta})
    rng = np.random.default_rng(SEED)
    a, b = rq3.loc[rq3.kelompok == "berubah", "delta_AP_stemming"].to_numpy(), rq3.loc[rq3.kelompok == "kontrol", "delta_AP_stemming"].to_numpy()
    if len(a) and len(b):
        boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
        rq3_ringkas = pd.DataFrame([{"rata_delta_berubah": a.mean(), "rata_delta_kontrol": b.mean(),
                                     "selisih": a.mean() - b.mean(), "ci_bawah": np.percentile(boot, 2.5),
                                     "ci_atas": np.percentile(boot, 97.5), "n_berubah": len(a), "n_kontrol": len(b)}])
    else:
        rq3_ringkas = pd.DataFrame()

    # query tanpa jawaban: apa yang dikembalikan sistem
    tj = per_query[per_query["tipe"] == "tanpa_jawaban"][["konfigurasi", "query_id", "n_hasil", "skor_teratas"]]
    tj = tj[tj["konfigurasi"].isin(["E3", "BM25_k1.2_b0.75"])].copy()
    pembanding = per_query[(per_query["tipe"] != "tanpa_jawaban")].groupby("konfigurasi")["skor_teratas"]
    tj["persentil_skor_vs_query_berjawaban"] = [
        float((pembanding.get_group(r.konfigurasi) <= r.skor_teratas).mean()) for r in tj.itertuples()]

    return {"per_query": per_query_cv, "ringkasan": ringkas.reset_index(), "per_tipe": per_tipe.reset_index(),
            "perbandingan_utama": utama, "ablation": ablation, "bertahap": bertahap,
            "pilihan_cv": pd.concat([pil_tfidf, pil_bm25], ignore_index=True),
            "rq3_per_query": rq3.reset_index(), "rq3_ringkas": rq3_ringkas, "tanpa_jawaban": tj,
            "meta": {"sidik_queries": sidik() if QUERIES_PATH.exists() else None, "seed": SEED,
                     "n_lipatan": N_LIPATAN, "n_bootstrap": n_boot, "n_query_berjawaban": len(ada),
                     "detik": round(time.time() - mulai, 1)}}


def simpan(hasil: dict, folder=HASIL_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for nama, isi in hasil.items():
        if nama == "meta":
            (folder / "meta.json").write_text(json.dumps(isi, indent=2), encoding="utf-8")
        else:
            isi.to_csv(folder / f"{nama}.csv", index=False, encoding="utf-8")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--buat-lipatan" in argv:
        buat_lipatan(muat_query()).to_csv(FOLDS_PATH, index=False)
        print("Dibuat:", FOLDS_PATH)
        return 0
    if "--cek-kunci" in argv:
        return 0 if periksa_kunci() else 1
    if not periksa_kunci():
        print("\nEksperimen dibatalkan: kunci query bermasalah.")
        return 1
    folds = pd.read_csv(FOLDS_PATH, dtype={"query_id": str})
    hasil = jalankan(muat_query(), folds, pd.read_csv(DATASET_PATH))
    simpan(hasil)
    print(f"Selesai dalam {hasil['meta']['detik']} detik. Hasil ada di {HASIL_DIR}")
    print(hasil["perbandingan_utama"][["perbandingan", "rata_a", "rata_b", "relatif", "p_holm", "kriteria_terpenuhi"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
