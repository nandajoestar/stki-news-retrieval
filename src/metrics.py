"""Metrik evaluasi pencarian untuk satu query.

`ranked` adalah list ID dokumen urut dari yang teratas; `relevan` adalah himpunan ID relevan
(biner). Dokumen relevan yang tidak muncul di `ranked` dianggap tidak ditemukan.
"""
import math

NAMA_METRIK = ["P@5", "P@10", "Recall@10", "R-Precision", "AP", "nDCG@10", "RR"]


def _cek(relevan):
    if not relevan:
        raise ValueError("Himpunan relevan kosong: metrik tidak terdefinisi")


def precision_at_k(ranked, relevan, k):
    return sum(1 for d in ranked[:k] if d in relevan) / k


def recall_at_k(ranked, relevan, k):
    _cek(relevan)
    return sum(1 for d in ranked[:k] if d in relevan) / len(relevan)


def r_precision(ranked, relevan):
    _cek(relevan)
    r = len(relevan)
    return sum(1 for d in ranked[:r] if d in relevan) / r


def average_precision(ranked, relevan):
    _cek(relevan)
    ketemu, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in relevan:
            ketemu += 1
            total += ketemu / i
    return total / len(relevan)


def ndcg_at_k(ranked, relevan, k=10):
    _cek(relevan)
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevan)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevan), k) + 1))
    return dcg / ideal


def reciprocal_rank(ranked, relevan):
    _cek(relevan)
    for i, d in enumerate(ranked, 1):
        if d in relevan:
            return 1 / i
    return 0.0


def metrik_query(ranked, relevan) -> dict:
    relevan = set(relevan)
    return {"P@5": precision_at_k(ranked, relevan, 5), "P@10": precision_at_k(ranked, relevan, 10),
            "Recall@10": recall_at_k(ranked, relevan, 10), "R-Precision": r_precision(ranked, relevan),
            "AP": average_precision(ranked, relevan), "nDCG@10": ndcg_at_k(ranked, relevan, 10),
            "RR": reciprocal_rank(ranked, relevan)}
