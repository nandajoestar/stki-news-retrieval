"""RAG ekstraktif berbukti dengan gerbang kecukupan bukti (terinspirasi CRAG).

Alur: pertanyaan -> retrieval (TF-IDF produksi) -> 5 artikel teratas -> ukur kecukupan bukti
-> (kurang) tolak | (cukup/ragu) kalimat bukti dari 3 artikel teratas dengan kutipan [n].
Mode LLM bersifat opsional dan hanya boleh merangkum kalimat bukti; bila gagal, kembali ke ekstraktif.
Diadaptasi sebagai acuan desain dari materi praktikum STKI (P10 dan P11); kode tidak disalin.
"""
import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import BASE_DIR
from .preprocessing import preprocess

AMBANG_PATH = BASE_DIR / "data" / "rag_ambang.json"
SINYAL = ("cakupan_berbobot", "cakupan", "skor_top1")
SINYAL_UTAMA = "cakupan_berbobot"
K_ARTIKEL = 5       # artikel yang diambil dari retrieval
N_BUKTI = 3         # artikel teratas yang disumbang kalimat buktinya


def pisah_kalimat(teks: str) -> list:
    """Memecah teks menjadi kalimat; pemisah hanya tanda baca akhir diikuti huruf kapital atau angka."""
    teks = re.sub(r"\s+", " ", teks or "").strip()
    return [k.strip() for k in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“‘(\[])', teks) if k.strip()]


def term_query(pertanyaan: str) -> list:
    """Term unik (hasil praproses penuh) dari pertanyaan, urutan kemunculan dipertahankan."""
    return list(dict.fromkeys(preprocess(pertanyaan)))


def zona(nilai: float, t_lo: float, t_hi: float) -> str:
    """kurang: di bawah t_lo | ragu: t_lo sampai t_hi (bila t_lo < t_hi) | cukup: sisanya."""
    if nilai < t_lo:
        return "kurang"
    if t_lo < t_hi and nilai <= t_hi:
        return "ragu"
    return "cukup"


def muat_ambang(path=AMBANG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class HasilRag:
    pertanyaan: str
    zona: str
    sinyal: dict
    ditolak: bool
    alasan: str = ""
    jawaban: list = field(default_factory=list)   # [{"nomor", "id", "kalimat"}]
    sumber: list = field(default_factory=list)    # [{"nomor", "id", "judul", "sumber", "waktu", "link", "skor"}]
    mode: str = "ekstraktif"
    catatan: str = ""
    teks_llm: str = ""
    waktu_ms: float = 0.0

    def ke_dict(self) -> dict:
        return asdict(self)


class TanyaBerita:
    def __init__(self, engine, ambang=None, sinyal_utama: str = SINYAL_UTAMA, llm=None,
                 k: int = K_ARTIKEL, n_bukti: int = N_BUKTI):
        self.engine, self.model = engine, engine.model
        self.ambang = muat_ambang() if ambang is None else ambang
        self.sinyal_utama, self.llm, self.k, self.n_bukti = sinyal_utama, llm, k, n_bukti
        self.idf_maks = math.log10(self.model.n_docs) + 1      # bobot untuk term di luar korpus

    # ---------- sinyal kecukupan bukti ----------
    def hitung_sinyal(self, pertanyaan: str):
        """Mengembalikan (sinyal, istilah, ranking). Cakupan dihitung terhadap gabungan term k artikel teratas.
        cakupan_berbobot memberi bobot IDF; term di luar korpus diberi bobot maksimum karena paling khas."""
        istilah = term_query(pertanyaan)
        ranking = self.engine.ranking_penuh(pertanyaan)
        teratas = ranking[:self.k]
        if not istilah or not teratas:
            return {"cakupan_berbobot": 0.0, "cakupan": 0.0, "skor_top1": 0.0}, istilah, ranking
        gabungan = set().union(*(set(self.model.doc_vectors[d]) for d, _ in teratas))
        bobot = {t: self.model.idf.get(t, self.idf_maks) for t in istilah}
        return ({"cakupan_berbobot": sum(w for t, w in bobot.items() if t in gabungan) / sum(bobot.values()),
                 "cakupan": sum(t in gabungan for t in istilah) / len(istilah),
                 "skor_top1": teratas[0][1]}, istilah, ranking)

    # ---------- kalimat bukti ----------
    def kalimat_bukti(self, istilah: list, doc_id: int):
        """Kalimat (5 sampai 60 kata) dengan jumlah IDF term query terbesar; seri dimenangkan kalimat lebih awal."""
        terbaik, skor_terbaik = None, 0.0
        for kal in pisah_kalimat(self.engine.documents[doc_id]["isi"]):
            if not 5 <= len(kal.split()) <= 60:
                continue
            tokens = set(preprocess(kal))
            skor = sum(self.model.idf[t] for t in istilah if t in tokens and t in self.model.idf)
            if skor > skor_terbaik:
                terbaik, skor_terbaik = kal, skor
        return terbaik

    def _sumber(self, ranking: list) -> list:
        out = []
        for nomor, (d, s) in enumerate(ranking[:self.k], 1):
            doc = self.engine.documents[d]
            out.append({"nomor": nomor, "id": d, "judul": doc["judul"], "sumber": doc["sumber"],
                        "waktu": doc["waktu"], "link": doc["link"], "skor": round(s, 4)})
        return out

    # ---------- jawaban ----------
    def jawab(self, pertanyaan: str, mode: str = "ekstraktif") -> HasilRag:
        mulai = time.perf_counter()
        sinyal, istilah, ranking = self.hitung_sinyal(pertanyaan)
        a = self.ambang["sinyal"][self.sinyal_utama]
        nilai = sinyal[self.sinyal_utama]
        z = zona(nilai, a["t_lo"], a["t_hi"])
        sumber = self._sumber(ranking)

        def selesai(h: HasilRag) -> HasilRag:
            h.waktu_ms = (time.perf_counter() - mulai) * 1000
            return h

        if z == "kurang":
            return selesai(HasilRag(pertanyaan, z, sinyal, True, sumber=sumber,
                                    alasan=f"Bukti dalam artikel yang tersedia tidak cukup ({self.sinyal_utama} "
                                           f"{nilai:.2f} di bawah ambang {a['t_lo']:.2f}). Artikel terdekat ditampilkan sebagai sumber."))
        bukti = []
        for nomor, (d, _) in enumerate(ranking[:self.n_bukti], 1):
            kal = self.kalimat_bukti(istilah, d)
            if kal:
                bukti.append({"nomor": nomor, "id": d, "kalimat": kal})
        if not bukti:
            return selesai(HasilRag(pertanyaan, z, sinyal, True, sumber=sumber,
                                    alasan="Tidak ada kalimat dalam artikel teratas yang memuat kata kunci pertanyaan."))
        hasil = HasilRag(pertanyaan, z, sinyal, False, jawaban=bukti, sumber=sumber,
                         catatan="Bukti terbatas, periksa sumber." if z == "ragu" else "")
        if mode == "llm":
            self._llm(hasil)
        return selesai(hasil)

    def _llm(self, hasil: HasilRag) -> None:
        if self.llm is None:
            hasil.catatan = "LLM tidak tersedia, memakai jawaban ekstraktif."
            return
        prompt = bangun_prompt(hasil.pertanyaan, hasil.jawaban)
        try:
            teks = self.llm(prompt).strip()
        except Exception as e:                                    # LLM mati atau tidak terjangkau
            hasil.catatan = f"LLM gagal ({type(e).__name__}), memakai jawaban ekstraktif."
            return
        if "TIDAK CUKUP" in teks.upper():
            hasil.ditolak, hasil.jawaban, hasil.teks_llm = True, [], teks
            hasil.alasan = "Model menilai kalimat bukti tidak memuat jawaban."
            return
        nomor = {int(x) for x in re.findall(r"\[(\d+)\]", teks)}
        if not nomor or not nomor <= {b["nomor"] for b in hasil.jawaban}:
            hasil.catatan = "Jawaban LLM tidak memenuhi aturan kutipan, memakai jawaban ekstraktif."
            return
        hasil.mode, hasil.teks_llm = "llm", teks


def bangun_prompt(pertanyaan: str, bukti: list) -> str:
    kutipan = "\n".join(f"[{b['nomor']}] {b['kalimat']}" for b in bukti)
    return ("Kamu menjawab pertanyaan hanya dari kutipan artikel berita berikut.\n"
            "Aturan: (1) pakai hanya informasi pada kutipan; (2) akhiri setiap kalimat jawaban dengan nomor "
            "sumber seperti [1]; (3) jika kutipan tidak memuat jawabannya, balas persis: TIDAK CUKUP.\n\n"
            f"Kutipan:\n{kutipan}\n\nPertanyaan: {pertanyaan}\nJawaban singkat dalam bahasa Indonesia:")


def llm_ollama(model: str = "qwen2.5:3b", url: str = "http://localhost:11434/api/generate", timeout: int = 120):
    """Pembungkus Ollama lokal (HTTP biasa, tanpa dependensi tambahan). Suhu 0."""
    def panggil(prompt: str) -> str:
        data = json.dumps({"model": model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0}}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))["response"]
    return panggil


def periksa_kutipan(hasil: HasilRag, engine) -> dict:
    """Pemeriksaan otomatis: nomor kutipan ada di daftar sumber, id cocok, dan kalimat bukti
    muncul persis di teks artikel yang dikutip."""
    masalah = []
    sumber = {s["nomor"]: s["id"] for s in hasil.sumber}
    for b in hasil.jawaban:
        if b["nomor"] not in sumber:
            masalah.append(f"nomor {b['nomor']} tidak ada di daftar sumber")
        elif sumber[b["nomor"]] != b["id"]:
            masalah.append(f"id kutipan [{b['nomor']}] tidak cocok dengan sumber")
        elif re.sub(r"\s+", " ", b["kalimat"]) not in re.sub(r"\s+", " ", engine.documents[b["id"]]["isi"]):
            masalah.append(f"kalimat [{b['nomor']}] tidak ditemukan di artikelnya")
    for x in re.findall(r"\[(\d+)\]", hasil.teks_llm):
        if int(x) not in sumber:
            masalah.append(f"kutipan LLM [{x}] di luar daftar sumber")
    return {"valid": not masalah, "masalah": masalah}
