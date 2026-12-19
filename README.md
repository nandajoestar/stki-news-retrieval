# Sistem Temu Kembali Informasi (STKI) - Mesin Pencari Berita

Proyek Tugas Akhir mata kuliah **Sistem Temu Kembali Informasi (STKI)**. Aplikasi web ini adalah mesin pencari artikel berita berbahasa Indonesia yang menerapkan pemrosesan teks, pembobotan **TF-IDF** (implementasi manual), dan pemeringkatan dengan **Cosine Similarity** melalui *inverted index*.

## Struktur Direktori

```text
stki-final-project/
├── data/
│   ├── processed/indonesia_news_clean.csv   # Dataset berita (500 artikel: Kompas, Tempo, Detik)
│   ├── queries.csv                          # 40 query uji + kunci relevansi (Tahap 3, terkunci)
│   ├── query_folds.csv                      # Pembagian 5 lipatan validasi silang (Tahap 5)
│   ├── rag_latihan.csv                      # 16 kueri latihan untuk kalibrasi gerbang RAG (Tahap 7)
│   ├── rag_uji_luar_korpus.csv              # 12 pertanyaan luar korpus untuk uji RAG (terkunci)
│   ├── rag_ambang.json                      # Ambang gerbang hasil kalibrasi (terkunci)
│   └── index/                               # stem_cache.json (di-commit agar build cepat); indeks .pkl dibuat otomatis, tidak di-commit
├── src/                                     # Inti algoritma STKI
│   ├── config.py                            # Path & parameter
│   ├── preprocessing.py                     # Cleaning, case folding, tokenizing, stopword, stemming
│   ├── tfidf.py                             # TF, IDF, vektor ternormalisasi, inverted index, cosine
│   ├── search_engine.py                     # Build/load indeks, ranking, peringkat, penjelasan skor, snippet
│   ├── build_index.py                       # Skrip membangun indeks
│   ├── check_queries.py                     # Pemeriksa otomatis query uji
│   ├── bm25.py                              # BM25 (pembanding TF-IDF)
│   ├── metrics.py                           # Metrik evaluasi (AP, nDCG, RR, dst.)
│   ├── eksperimen.py                        # Eksperimen Tahap 5 (validasi silang, statistik)
│   ├── eksperimen_lanjutan.py               # Analisis lanjutan Tahap 6 (post-hoc, eksploratif)
│   ├── rag.py                               # RAG ekstraktif berbukti dengan gerbang kecukupan bukti (Tahap 7)
│   ├── check_rag_data.py                    # Pemeriksa data latihan dan uji RAG
│   └── eksperimen_rag.py                    # Kalibrasi dan evaluasi RAG (Tahap 7)
├── app/                                     # Aplikasi web Flask
│   ├── app.py                               # Routing (/, /search, /document/<id>, /api/search)
│   ├── templates/                           # base, index, results, document
│   └── static/style.css
├── tests/                                   # Uji otomatis (pytest): test_search.py, test_tfidf.py, test_queries.py, test_metrics.py, test_bm25.py, test_eksperimen.py, test_lanjutan.py, test_rag.py
├── notebooks/
│   ├── 01_eda.ipynb                         # Tahap 1: Exploratory Data Analysis lengkap (17 bagian)
│   ├── 02_preprocessing.ipynb               # Tahap 2: peragaan, uji, dan analisis preprocessing
│   ├── 03_tfidf_cosine.ipynb                # Tahap 4: verifikasi TF-IDF, cosine, dan ranking
│   ├── 04_evaluasi.ipynb                    # Tahap 5: hasil eksperimen dan analisisnya
│   └── 05_analisis_kegagalan.ipynb          # Tahap 6: analisis kegagalan dan perbaikan yang diusulkan
├── results/                                 # Hasil eksperimen Tahap 5 (CSV, dihasilkan src.eksperimen)
├── docs/
│   ├── arsitektur.md                        # Penjelasan alur & rumus
│   ├── query_uji.md                         # Rancangan 40 query uji
│   ├── desain_eksperimen.md                 # Rancangan eksperimen Tahap 5 (dikunci sebelum dijalankan)
│   ├── analisis_lanjutan.md                 # Aturan analisis Tahap 6 (post-hoc, eksploratif)
│   └── desain_rag.md                        # Rancangan RAG Tahap 7 (dikunci sebelum evaluasi)
├── weekly_log.md                            # Catatan progres per tahap
├── requirements.txt
└── README.md
```

## Cara Menjalankan

```bash
# 1. Buat virtual environment (opsional tapi disarankan)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 2. Pasang dependensi
pip install -r requirements.txt

# 3. (Opsional) Eksplorasi data dan peragaan preprocessing
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_preprocessing.ipynb
jupyter notebook notebooks/03_tfidf_cosine.ipynb
jupyter notebook notebooks/04_evaluasi.ipynb
jupyter notebook notebooks/05_analisis_kegagalan.ipynb

# 4. Bangun indeks. Proses pertama lambat karena stemming Sastrawi,
#    hasil stemming di-cache sehingga build berikutnya cepat.
python -m src.build_index

# 5. Jalankan web (indeks dibangun otomatis bila belum ada)
python -m app.app              # buka http://127.0.0.1:5000

# 6. Jalankan pengujian
python -m pytest
```

Semua perintah dijalankan dari **root proyek**.

## Alur Sistem

1. **Preprocessing**: bersihkan noise portal berita (boilerplate Tempo, dateline Kompas, "Simak video" Detik, URL) → case folding → tokenizing → stopword removal → stemming (Sastrawi).
2. **Pembobotan TF-IDF**: `TF = 1 + log10(f)`, `IDF = log10(N/df) + 1`, vektor dokumen dinormalisasi L2. Judul dihitung dua kali agar lebih berpengaruh.
3. **Pencarian**: query diproses dengan pipeline yang sama, lalu skor cosine dihitung lewat inverted index dan diurutkan.
4. **Tampilan**: 10 hasil teratas dengan skor, cuplikan, dan tag; tersedia juga endpoint JSON `/api/search?q=...`.

## Progres Pengerjaan

Catatan progres tiap tahap (tanggal, rincian pekerjaan, temuan, dan keterbatasan) ada di [`weekly_log.md`](weekly_log.md).

| Tahap | Kegiatan | Status |
|-------|----------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | Selesai |
| 2 | Modul preprocessing teks (Sastrawi) | Selesai |
| 3 | 40 query uji dan kunci relevansi | Selesai |
| 4 | TF-IDF, cosine similarity, dan ranking | Selesai |
| 5 | Eksperimen | Selesai |
| 6 | Analisis kegagalan dan ekspor indeks/model | Selesai |
| 7 | RAG ekstraktif berbukti dengan gerbang kecukupan bukti (CRAG-inspired) | Sedang dikerjakan (rancangan terkunci) |
| 8 | Aplikasi web Flask (termasuk fitur Tanya Berita) dan finalisasi repositori | Belum |
| 9 | Laporan akhir dan demo | Belum |

## Catatan Dataset

Sumber: `final_merge_dataset.csv` (80.472 artikel), diambil 500 baris pertama. Format kolom `Waktu` berbeda antar sumber dan belum distandarkan.
