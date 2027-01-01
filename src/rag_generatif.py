"""RAG generatif (Tahap 9): konteks dari hybrid, jawaban LLM dengan kutipan [n], penolakan.

Interpretasi "top-5 chunk" pada docs/desain_dense_rag.md: diambil 5 artikel teratas dari hybrid,
masing-masing diwakili chunk terbaiknya (dense). Dengan begitu kutipan [1]..[5] menunjuk artikel berbeda.
Jika LLM tidak tersedia, jawaban kembali ke mode ekstraktif (src/rag.py), sesuai rancangan.
"""
import re

import numpy as np

from .dense import IndeksDense, rrf
from .rag import TanyaBerita, llm_ollama

MODEL_OLLAMA = "qwen2.5:3b"
K_KONTEKS = 5
TOKEN_TIDAK = "TIDAK CUKUP"


def konteks_hybrid(pertanyaan: str, engine, indeks: IndeksDense, emb, k: int = K_KONTEKS) -> list:
    """5 artikel teratas dari hybrid, masing-masing dengan chunk dense terbaiknya."""
    e3 = [d for d, _ in engine.ranking_penuh(pertanyaan)]
    q = emb.encode_query([pertanyaan])[0]
    dense = [d for d, _ in indeks.ranking(q)]
    teratas = rrf([e3, dense])[:k]
    sim = indeks.vektor @ q
    hasil = []
    for nomor, doc_id in enumerate(teratas, 1):
        mask = indeks.chunk_doc == doc_id
        if mask.any():
            idx_terbaik = np.flatnonzero(mask)[np.argmax(sim[mask])]
            skor = float(sim[idx_terbaik])
        else:
            skor = 0.0
        d = engine.documents[doc_id]
        hasil.append({"nomor": nomor, "id": doc_id, "judul": d["judul"], "sumber": d["sumber"],
                      "waktu": d["waktu"], "link": d["link"], "skor_chunk": round(skor, 4),
                      "teks": d["isi"]})
    return hasil


def prompt_rag(pertanyaan: str, konteks: list) -> str:
    blok = "\n\n".join(f"[{k['nomor']}] {k['judul']}\n{k['teks'][:1200]}" for k in konteks)
    return ("Kamu menjawab pertanyaan HANYA berdasarkan konteks berikut.\n"
            "Aturan: (1) pakai hanya informasi dalam konteks; (2) setiap kalimat jawaban diakhiri nomor "
            "sumber seperti [1] atau [2][3]; (3) jika konteks tidak memuat jawabannya, balas persis: "
            f"{TOKEN_TIDAK}. Jawab dalam bahasa Indonesia, singkat.\n\nKonteks:\n{blok}\n\n"
            f"Pertanyaan: {pertanyaan}\nJawaban:")


def periksa_kutipan(teks: str, jumlah_sumber: int) -> dict:
    """H6 otomatis: setiap nomor kutipan harus 1..jumlah_sumber, dan jawaban harus memuat setidaknya satu kutipan."""
    nomor = [int(x) for x in re.findall(r"\[(\d+)\]", teks)]
    di_luar = [n for n in nomor if not 1 <= n <= jumlah_sumber]
    return {"valid": bool(nomor) and not di_luar, "jumlah_kutipan": len(nomor), "di_luar_daftar": di_luar}


def jawab(pertanyaan: str, engine, indeks, emb, llm=None, fallback: TanyaBerita = None) -> dict:
    konteks = konteks_hybrid(pertanyaan, engine, indeks, emb)
    llm = llm or llm_ollama(MODEL_OLLAMA)
    try:
        teks = llm(prompt_rag(pertanyaan, konteks)).strip()
    except Exception as e:
        if fallback is None:
            return {"pertanyaan": pertanyaan, "mode": "gagal", "ditolak": True, "teks": "",
                    "kutipan": {"valid": False}, "catatan": f"LLM gagal: {type(e).__name__}", "sumber": konteks}
        h = fallback.jawab(pertanyaan)
        return {"pertanyaan": pertanyaan, "mode": "ekstraktif", "ditolak": h.ditolak,
                "teks": " | ".join(b["kalimat"] for b in h.jawaban), "kutipan": {"valid": True},
                "catatan": "LLM tidak aktif, memakai jawaban ekstraktif", "sumber": konteks}
    if TOKEN_TIDAK in teks.upper():
        return {"pertanyaan": pertanyaan, "mode": "llm", "ditolak": True, "teks": teks,
                "kutipan": {"valid": True, "jumlah_kutipan": 0, "di_luar_daftar": []}, "catatan": "", "sumber": konteks}
    return {"pertanyaan": pertanyaan, "mode": "llm", "ditolak": False, "teks": teks,
            "kutipan": periksa_kutipan(teks, len(konteks)), "catatan": "", "sumber": konteks}

