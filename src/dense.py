"""Dense embedding, chunking, indeks NumPy, dan Reciprocal Rank Fusion (Tahap 9).

Sesuai docs/desain_dense_rag.md: intfloat/multilingual-e5-small dengan prefiks "query: " dan
"passage: ", chunk ~180 kata dengan overlap, skor dokumen = skor chunk terbaik, penyimpanan .npy,
dan RRF dengan k = 60 tanpa bobot. Tanpa FAISS.
"""
import hashlib
from pathlib import Path

import numpy as np

MODEL_E5 = "intfloat/multilingual-e5-small"
PREFIX_QUERY = "query: "
PREFIX_PASSAGE = "passage: "
PANJANG_CHUNK = 180
OVERLAP = 40
K_RRF = 60
KEDALAMAN_FUSI = 100


def chunk_teks(teks: str, panjang: int = PANJANG_CHUNK, overlap: int = OVERLAP) -> list:
    """Potong teks menjadi chunk ~`panjang` kata dengan overlap `overlap` kata antar chunk."""
    if overlap >= panjang:
        raise ValueError("overlap harus lebih kecil dari panjang")
    kata = (teks or "").split()
    if not kata:
        return []
    langkah = panjang - overlap
    chunks = []
    for awal in range(0, len(kata), langkah):
        chunks.append(" ".join(kata[awal:awal + panjang]))
        if awal + panjang >= len(kata):
            break
    return chunks


class EmbedderE5:
    """multilingual-e5-small via sentence-transformers. Impor malas: tes tidak butuh paket ini."""

    def __init__(self, nama: str = MODEL_E5, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(nama, device=device)

    def encode_query(self, teks: list) -> np.ndarray:
        return self._encode([PREFIX_QUERY + t for t in teks])

    def encode_passage(self, teks: list) -> np.ndarray:
        return self._encode([PREFIX_PASSAGE + t for t in teks])

    def _encode(self, teks: list) -> np.ndarray:
        v = self.model.encode(teks, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class EmbedderPalsu:
    """Embedder deterministik untuk tes logika (tanpa unduhan). Vektor dari hash teks tanpa prefiks."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.terlihat_query, self.terlihat_passage = [], []

    def _vektor(self, teks: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for kata in teks.lower().split():
            h = int(hashlib.md5(kata.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_query(self, teks: list) -> np.ndarray:
        self.terlihat_query.extend(teks)
        return np.vstack([self._vektor(t) for t in teks]) if teks else np.zeros((0, self.dim), np.float32)

    def encode_passage(self, teks: list) -> np.ndarray:
        self.terlihat_passage.extend(teks)
        return np.vstack([self._vektor(t) for t in teks]) if teks else np.zeros((0, self.dim), np.float32)


class IndeksDense:
    """Matriks vektor chunk (L2-normal) dan pemetaan chunk -> dokumen. Skor dokumen = chunk terbaik."""

    def __init__(self, vektor: np.ndarray, chunk_doc: np.ndarray):
        self.vektor = vektor.astype(np.float32)
        self.chunk_doc = chunk_doc.astype(np.int64)

    @classmethod
    def bangun(cls, dokumen: list, embedder, panjang: int = PANJANG_CHUNK, overlap: int = OVERLAP):
        """dokumen: list teks (isi artikel). Indeks id dokumen = urutan dalam list."""
        chunks, chunk_doc = [], []
        for doc_id, teks in enumerate(dokumen):
            for c in chunk_teks(teks, panjang, overlap):
                chunks.append(c)
                chunk_doc.append(doc_id)
        if not chunks:
            return cls(np.zeros((0, 1), np.float32), np.zeros(0, np.int64))
        vektor = embedder.encode_passage(chunks)
        return cls(vektor, np.asarray(chunk_doc))

    def simpan(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "chunk_vektor.npy", self.vektor)
        np.save(folder / "chunk_doc.npy", self.chunk_doc)

    @classmethod
    def muat(cls, folder: Path):
        return cls(np.load(folder / "chunk_vektor.npy"), np.load(folder / "chunk_doc.npy"))

    def ranking(self, query_vektor: np.ndarray, kedalaman: int = KEDALAMAN_FUSI) -> list:
        """[(doc_id, skor)] urut skor menurun; seri diurut doc_id naik. Hanya dokumen dengan chunk."""
        if self.vektor.shape[0] == 0:
            return []
        sim = self.vektor @ np.asarray(query_vektor, np.float32).ravel()
        skor = {}
        for s, d in zip(sim.tolist(), self.chunk_doc.tolist()):
            if d not in skor or s > skor[d]:
                skor[d] = s
        urut = sorted(skor.items(), key=lambda x: (-x[1], x[0]))
        return urut[:kedalaman]


def rrf(daftar_peringkat: list, k: int = K_RRF, kedalaman: int = KEDALAMAN_FUSI) -> list:
    """Reciprocal Rank Fusion: skor(d) = sum_i 1 / (k + rank_i(d)), rank mulai 1.

    daftar_peringkat: list of ranking, tiap ranking list doc_id urut dari teratas (skor diabaikan).
    Hanya `kedalaman` teratas tiap ranking yang dipakai. Seri diurut doc_id naik."""
    skor = {}
    for ranking in daftar_peringkat:
        for rank, doc_id in enumerate(ranking[:kedalaman], 1):
            skor[doc_id] = skor.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(skor.items(), key=lambda x: (-x[1], x[0]))]
