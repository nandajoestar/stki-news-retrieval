"""Aplikasi web Flask: pencarian (TF-IDF, mode kata, dan hybrid eksploratif) dan Tanya Berita
(ekstraktif bawaan, atau generatif dengan Ollama eksploratif). Rancangan: docs/desain_aplikasi_dense.md.

Jalankan dari root proyek:  python -m app.app
"""
from flask import Flask, abort, jsonify, render_template, request

from src.config import TOP_K
from src.dense import K_RRF, KEDALAMAN_FUSI, IndeksDense
from src.hybrid_eval import INDEX_DIR
from src.mode_pencarian import LABEL, MODES, bangun_mode, normalisasi_mode
from src.rag import TanyaBerita, llm_ollama
from src.rag_generatif import MODEL_OLLAMA, jawab as jawab_generatif
from src.search_engine import SearchEngine

app = Flask(__name__)
_engine = None
_tanya = None
_dense_state = None        # None = belum dicoba; False = gagal; (emb, indeks) = siap
_llm = None
PANJANG_MAKS = 300
MODE_HYBRID = "hybrid"
MESIN = ("ekstraktif", "generatif")


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine.load_or_build()
    return _engine


def get_tanya() -> TanyaBerita:
    global _tanya
    if _tanya is None:
        _tanya = TanyaBerita(get_engine())
    return _tanya


def get_dense():
    """(embedder, indeks) jika tersedia, atau None. Dicoba sekali; gagal tidak dicoba ulang."""
    global _dense_state
    if _dense_state is None:
        try:
            from src.dense import EmbedderE5
            indeks = IndeksDense.muat(INDEX_DIR)
            _dense_state = (EmbedderE5(), indeks)
        except Exception:
            _dense_state = False
    return _dense_state or None


def get_llm():
    global _llm
    if _llm is None:
        _llm = llm_ollama(MODEL_OLLAMA)
    return _llm


def set_dense_untuk_tes(state):
    """Hanya untuk tes: (embedder, indeks), False, atau None."""
    global _dense_state
    _dense_state = state


def set_llm_untuk_tes(llm):
    global _llm
    _llm = llm


def _ambil_pertanyaan():
    mentah = request.args.get("q", "").strip()
    if len(mentah) > PANJANG_MAKS:
        return mentah[:PANJANG_MAKS], True
    return mentah, False


def hybrid_search(query: str, top_k: int = TOP_K):
    """RRF(TF-IDF produksi, dense), k = 60. Mengembalikan (hasil, catatan)."""
    dense = get_dense()
    if dense is None:
        hasil = get_engine().search(query, top_k=top_k)
        return hasil, "Indeks dense atau model E5 tidak tersedia. Ditampilkan hasil TF-IDF."
    emb, indeks = dense
    e3 = [d for d, _ in get_engine().ranking_penuh(query)][:KEDALAMAN_FUSI]
    dn = [d for d, _ in indeks.ranking(emb.encode_query([query])[0])]
    skor = {}
    for ranking in (e3, dn):
        for rank, doc_id in enumerate(ranking, 1):
            skor[doc_id] = skor.get(doc_id, 0.0) + 1.0 / (K_RRF + rank)
    teratas = sorted(skor, key=lambda d: (-skor[d], d))[:top_k]
    hasil = []
    for doc_id in teratas:
        doc = dict(get_engine().documents[doc_id])
        doc["score"] = round(skor[doc_id], 4)
        doc["snippet"] = SearchEngine._snippet(doc["isi"], query)
        hasil.append(doc)
    return hasil, None


def _normal_generatif(h: dict) -> dict:
    sumber = []
    for s in h.get("sumber", []):
        sumber.append({"nomor": s["nomor"], "id": s["id"], "judul": s["judul"], "sumber": s["sumber"],
                       "waktu": s["waktu"], "link": s["link"], "skor": s.get("skor_chunk", 0.0)})
    return {"ditolak": h["ditolak"], "mode": h["mode"], "teks": h.get("teks", ""),
            "alasan": "Model menilai konteks tidak memuat jawabannya." if h["ditolak"] else "",
            "catatan": h.get("catatan", ""), "sumber": sumber, "zona": None, "jawaban": []}


def jawab_tanya(pertanyaan: str, mesin: str):
    """Mengembalikan (hasil, catatan_mesin, mesin_dipakai)."""
    if mesin == "generatif":
        dense = get_dense()
        if dense is None:
            h = get_tanya().jawab(pertanyaan)
            return h, "Indeks dense atau Ollama tidak tersedia. Dipakai jawaban ekstraktif.", "ekstraktif"
        emb, indeks = dense
        h = jawab_generatif(pertanyaan, get_engine(), indeks, emb, llm=get_llm(), fallback=get_tanya())
        return _normal_generatif(h), None, "generatif"
    return get_tanya().jawab(pertanyaan), None, "ekstraktif"


@app.route("/")
def index():
    return render_template("index.html", total=len(get_engine().documents))


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "dasar")
    catatan = None
    if mode == MODE_HYBRID:
        results, catatan = hybrid_search(query, top_k=TOP_K) if query else ([], None)
    else:
        mode = normalisasi_mode(mode)
        results = bangun_mode(mode).search(query, top_k=TOP_K) if query else []
    pilihan = [(m, LABEL[m]) for m in MODES] + [(MODE_HYBRID, "Hybrid TF-IDF + dense (eksploratif)")]
    return render_template("results.html", query=query, results=results, mode=mode, catatan=catatan,
                           pilihan_mode=pilihan)


@app.route("/tanya")
def tanya():
    pertanyaan, dipotong = _ambil_pertanyaan()
    mesin = request.args.get("mesin", "ekstraktif")
    mesin = mesin if mesin in MESIN else "ekstraktif"
    hasil = catatan_mesin = mesin_dipakai = None
    if pertanyaan:
        hasil, catatan_mesin, mesin_dipakai = jawab_tanya(pertanyaan, mesin)
    return render_template("tanya.html", pertanyaan=pertanyaan, hasil=hasil, dipotong=dipotong,
                           mesin=mesin, mesin_dipakai=mesin_dipakai, catatan_mesin=catatan_mesin)


@app.route("/api/tanya")
def api_tanya():
    pertanyaan, dipotong = _ambil_pertanyaan()
    mesin = request.args.get("mesin", "ekstraktif")
    mesin = mesin if mesin in MESIN else "ekstraktif"
    if not pertanyaan:
        return jsonify({"pertanyaan": "", "dipotong": False, "ditolak": True, "zona": None,
                        "alasan": "Pertanyaan kosong.", "jawaban": [], "sumber": [], "mode": "ekstraktif"})
    h, catatan_mesin, mesin_dipakai = jawab_tanya(pertanyaan, mesin)
    if mesin_dipakai == "generatif":
        return jsonify({"pertanyaan": pertanyaan, "dipotong": dipotong, "mesin": mesin_dipakai,
                        "ditolak": h["ditolak"], "teks": h["teks"], "alasan": h["alasan"],
                        "catatan": h["catatan"], "sumber": h["sumber"], "mode": h["mode"]})
    dikutip = {b["nomor"] for b in h.jawaban}
    sumber = [dict(s, dikutip=s["nomor"] in dikutip) for s in h.sumber]
    return jsonify({"pertanyaan": pertanyaan, "dipotong": dipotong, "mesin": mesin_dipakai,
                    "ditolak": h.ditolak, "zona": h.zona, "alasan": h.alasan, "catatan": h.catatan,
                    "catatan_mesin": catatan_mesin, "jawaban": h.jawaban, "sumber": sumber, "mode": h.mode})


@app.route("/document/<int:doc_id>")
def document(doc_id):
    doc = get_engine().get_document(doc_id)
    if doc is None:
        abort(404)
    return render_template("document.html", doc=doc)


@app.route("/api/search")
def api_search():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "dasar")
    if mode == MODE_HYBRID:
        results, catatan = hybrid_search(query, top_k=TOP_K) if query else ([], None)
    else:
        mode = normalisasi_mode(mode)
        results = bangun_mode(mode).search(query, top_k=TOP_K) if query else []
        catatan = None
    return jsonify({"query": query, "mode": mode, "catatan": catatan, "count": len(results), "results": [
        {k: r[k] for k in ("id", "judul", "sumber", "waktu", "link", "score")}
        for r in results]})


if __name__ == "__main__":
    app.run(debug=True)
