"""Aplikasi web Flask untuk mesin pencari berita dan fitur Tanya Berita.

Jalankan dari root proyek:  python -m app.app
"""
from flask import Flask, abort, jsonify, render_template, request

from src.config import TOP_K
from src.rag import TanyaBerita
from src.mode_pencarian import LABEL, MODES, bangun_mode, normalisasi_mode
from src.search_engine import SearchEngine

app = Flask(__name__)
_engine = None
_tanya = None
PANJANG_MAKS = 300   # karakter; pertanyaan lebih panjang dipotong (rancangan bagian 4, poin 5)


def get_engine() -> SearchEngine:
    """Muat indeks sekali saja (dibangun otomatis jika belum ada)."""
    global _engine
    if _engine is None:
        _engine = SearchEngine.load_or_build()
    return _engine


def get_tanya() -> TanyaBerita:
    """Fitur Tanya Berita dengan ambang yang sudah dikunci (data/rag_ambang.json). Mode ekstraktif."""
    global _tanya
    if _tanya is None:
        _tanya = TanyaBerita(get_engine())
    return _tanya


def _ambil_pertanyaan():
    """Mengembalikan (pertanyaan, dipotong). Input kosong menghasilkan ('', False)."""
    mentah = request.args.get("q", "").strip()
    if len(mentah) > PANJANG_MAKS:
        return mentah[:PANJANG_MAKS], True
    return mentah, False


@app.route("/")
def index():
    return render_template("index.html", total=len(get_engine().documents))


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    mode = normalisasi_mode(request.args.get("mode", "dasar"))
    results = bangun_mode(mode).search(query, top_k=TOP_K) if query else []
    return render_template("results.html", query=query, results=results, mode=mode,
                           pilihan_mode=[(m, LABEL[m]) for m in MODES])


@app.route("/tanya")
def tanya():
    pertanyaan, dipotong = _ambil_pertanyaan()
    hasil = get_tanya().jawab(pertanyaan) if pertanyaan else None
    return render_template("tanya.html", pertanyaan=pertanyaan, hasil=hasil, dipotong=dipotong)


@app.route("/api/tanya")
def api_tanya():
    pertanyaan, dipotong = _ambil_pertanyaan()
    if not pertanyaan:
        return jsonify({"pertanyaan": "", "dipotong": False, "ditolak": True, "zona": None,
                        "alasan": "Pertanyaan kosong.", "jawaban": [], "sumber": [], "mode": "ekstraktif"})
    h = get_tanya().jawab(pertanyaan)
    dikutip = {b["nomor"] for b in h.jawaban}
    sumber = [dict(s, dikutip=s["nomor"] in dikutip) for s in h.sumber]
    return jsonify({"pertanyaan": pertanyaan, "dipotong": dipotong, "ditolak": h.ditolak, "zona": h.zona,
                    "alasan": h.alasan, "catatan": h.catatan, "jawaban": h.jawaban, "sumber": sumber,
                    "mode": h.mode})


@app.route("/document/<int:doc_id>")
def document(doc_id):
    doc = get_engine().get_document(doc_id)
    if doc is None:
        abort(404)
    return render_template("document.html", doc=doc)


@app.route("/api/search")
def api_search():
    query = request.args.get("q", "").strip()
    mode = normalisasi_mode(request.args.get("mode", "dasar"))
    results = bangun_mode(mode).search(query, top_k=TOP_K) if query else []
    return jsonify({"query": query, "mode": mode, "count": len(results), "results": [
        {k: r[k] for k in ("id", "judul", "sumber", "waktu", "link", "score")}
        for r in results]})


if __name__ == "__main__":
    app.run(debug=True)
