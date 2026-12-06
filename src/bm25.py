"""BM25 (Okapi) yang diimplementasikan manual sebagai pembanding TF-IDF.

  IDF(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))          (varian non-negatif)
  skor(d,q) = sum_t IDF(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * |d| / avgdl))
Setiap term unik pada query dihitung satu kali.
"""
import math
from collections import defaultdict


class Bm25Model:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.idf, self.postings = {}, {}
        self.doc_len, self.avgdl, self.n_docs = [], 0.0, 0

    def fit(self, tokenized_docs: list) -> "Bm25Model":
        self.n_docs = len(tokenized_docs)
        self.doc_len = [len(t) for t in tokenized_docs]
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs else 0.0
        post = defaultdict(list)
        for doc_id, tokens in enumerate(tokenized_docs):
            cacah = defaultdict(int)
            for t in tokens:
                cacah[t] += 1
            for t, f in cacah.items():
                post[t].append((doc_id, f))
        self.postings = dict(post)
        self.idf = {t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        return self

    def skor(self, query_tokens: list) -> dict:
        """Skor BM25 {doc_id: skor} untuk dokumen yang memuat minimal satu term query."""
        hasil = defaultdict(float)
        for t in set(query_tokens):
            if t not in self.idf:
                continue
            for doc_id, f in self.postings[t]:
                penyebut = f + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                hasil[doc_id] += self.idf[t] * f * (self.k1 + 1) / penyebut
        return hasil
