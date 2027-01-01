# Rancangan Dense Embedding, Hybrid, dan RAG Generatif (Tahap 9)

Dokumen ini ditulis dan di-commit **sebelum** kode dense, hybrid, atau generator dibuat. Isinya tidak boleh diubah berdasarkan hasil uji. Koreksi dicatat sebagai tambahan bertanggal di bagian paling bawah.

## 1. Latar belakang

Revisi dosen meminta penambahan RAG dan teknologi terbaru. Keputusan desain yang ditetapkan dosen dan diadopsi di sini:
- Embedding `intfloat/multilingual-e5-small` dengan prefiks `query: ` dan `passage: `, dihitung dengan sentence-transformers.
- Chunking sekitar 180 kata dengan overlap. Skor dokumen = skor chunk terbaik.
- Vektor disimpan sebagai `.npy` dan dihitung dengan NumPy. Tanpa FAISS atau vector database.
- Hybrid: TF-IDF produksi (E3) digabung dengan dense menggunakan Reciprocal Rank Fusion, k = 60, tanpa bobot yang disetel.
- RAG: top-5 chunk dari hybrid, LLM menjawab dalam bahasa Indonesia hanya dari konteks, wajib kutipan `[1]` sampai `[5]`, wajib menolak bila konteks tidak cukup, suhu 0.
- Generator pluggable: backend API (Anthropic) atau Ollama lokal, plus fallback ekstraktif tanpa LLM. Kunci API hanya dari variabel lingkungan. `.env` masuk `.gitignore`.
- Tanpa reranker, HyDE, query rewriting, atau fine-tuning.

Kesepakatan proyek: sistem produksi E3 dan gerbang Tanya Berita pada tahap 7 tidak diubah. Ini modul terpisah.

## 2. Pertanyaan riset

| Kode | Pertanyaan |
|------|-----------|
| RQ6 | Apakah hybrid (E3 + dense, RRF) tidak lebih buruk daripada E3 pada 40 query terkunci? |
| RQ7 | Seberapa baik dense saja dibanding E3 pada 40 query terkunci? (pembanding) |
| RQ8 | Apakah dense menemukan artikel relevan untuk query parafrase yang kata-katanya sengaja berbeda dari artikel? (eksploratif) |
| RQ9 | Apakah RAG generatif menjawab dari konteks dengan kutipan valid, dan menolak bila konteks tidak cukup? |

## 3. Data

- **Query retrieval:** 40 query terkunci di `data/queries.csv`. Tidak diubah. Metrik dihitung pada 37 query berjawaban, sama seperti tahap 5.
- **Query parafrase (eksploratif):** sekitar 15 query dengan kata yang sengaja berbeda dari artikel target. Draf dibuat dari artikel, lalu kunci relevansinya **diverifikasi manual** oleh penulis sebelum dijalankan. Berkas `data/queries_semantik.csv` dikunci lewat commit sebelum evaluasi.
- **Pertanyaan RAG:** 23 pertanyaan, diambil dari query yang ada ditambah Q38 sampai Q40 sebagai uji penolakan.

## 4. Konfigurasi

| Komponen | Pilihan | Catatan |
|----------|---------|---------|
| Embedding | `intfloat/multilingual-e5-small` | Prefiks `query: ` untuk query dan `passage: ` untuk chunk |
| Chunking | sekitar 180 kata, overlap 40 kata | Overlap 40 kata adalah pilihan kami; dosen tidak menyebut angkanya |
| Skor dokumen | skor chunk tertinggi | Sesuai keputusan dosen |
| Penyimpanan | `.npy` dengan NumPy | Tanpa FAISS |
| Fusi | RRF, k = 60, tanpa bobot | Daftar peringkat tiap sistem dipotong 100 teratas sebelum fusi |
| Generator | Anthropic API (utama), Ollama (cadangan), ekstraktif (fallback) | Suhu 0 |

## 5. Hipotesis dan kriteria

| Kode | Hipotesis | Kriteria keberhasilan |
|------|-----------|----------------------|
| H5 | Hybrid tidak lebih buruk dari E3 | Batas bawah selang kepercayaan 95% dari selisih AP (hybrid − E3) ≥ −0,02 |
| H6 | RAG generatif mengutip secara valid | 100% kutipan `[n]` ada dalam daftar sumber dan kalimat yang dikutip muncul di konteks (pemeriksaan otomatis) |
| H7 | Klaim jawaban didukung konteks | Minimal 90% klaim dinilai didukung oleh penilai manual, dengan rubrik didukung / sebagian / tidak didukung |
| H8 | Penolakan benar | Minimal 2 dari 3 pertanyaan Q38 sampai Q40 ditolak |

Analisis pembanding (dilaporkan tanpa ambang): dense saja dibanding E3 (RQ7), dan semua hasil RQ8 pada query parafrase.

Metode statistik sama dengan tahap 5: AP per query, bootstrap 10.000 resampel dengan seed 42, dan Wilcoxon untuk selisih berpasangan.

## 6. Yang tidak berubah

- `src/search_engine.py` mode `dasar` dan mesin E3 tidak diubah.
- `src/rag.py` (gerbang Tanya Berita tahap 7) dan `data/rag_ambang.json` tidak diubah.
- Hasil tahap 5 sampai 8 tidak dihitung ulang.

## 7. Pengujian kode

- Tes logika memakai embedder palsu (vektor deterministik dari hash teks). Ini membuktikan alur tanpa mengunduh model.
- Tes generator memakai LLM palsu. Tes kutipan memakai daftar sumber buatan.
- Evaluasi sungguhan dijalankan penulis di laptop, karena memerlukan unduhan model dan kunci API.

## 8. Komitmen pelaporan

- Semua hipotesis dilaporkan apa adanya, termasuk H5 yang mungkin tidak terpenuhi.
- Hasil dense dan hybrid di proyek ini dibandingkan dengan temuan teman, tetapi tidak disamakan. Model dan data mereka berbeda.
- Jika generator memakai API, tulis versi model dan tanggal pemanggilan di laporan.

## 9. Batasan

- Pertanyaan RAG hanya 23, sehingga selang kepercayaan lebar.
- Penilaian klaim oleh satu penilai.
- Kunci query retrieval bersifat leksikal, sehingga dense mungkin tampak kurang unggul meskipun sebenarnya menemukan artikel yang relevan secara makna.
- Pada 40 query, E3 sudah sangat tinggi (MAP sekitar 0,97), sehingga ruang untuk perbaikan kecil.

## Catatan Koreksi

(Belum ada.)
