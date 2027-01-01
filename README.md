# Mesin Pencari Berita Indonesia

> Tugas Akhir mata kuliah **Sistem Temu Kembali Informasi (STKI)**.
> Mesin pencari artikel berita berbahasa Indonesia dengan **TF-IDF + Cosine Similarity** (dibangun manual), pemrosesan bahasa Indonesia (Sastrawi), dan fitur **Tanya Berita** yang menjawab dengan kutipan dari artikel, atau menolak bila buktinya tidak cukup.

Proyek ini berjalan di laptop dan dibuka lewat browser. Semua eksperimen direncanakan dan **dikunci lewat commit sebelum dijalankan**, dan hasilnya dilaporkan apa adanya, termasuk yang tidak terpenuhi.

---

## Fitur

| Fitur | Keterangan |
|---|---|
| **Pencarian TF-IDF** | Ranking dengan cosine similarity lewat inverted index, 10 hasil teratas dengan cuplikan dan tag |
| **Tiga mode kata** | *Bentuk dasar* (bawaan), *Kata persis*, dan *Bentuk dasar, nama diri dilindungi* |
| **Tanya Berita** | Jawaban berupa kalimat asli dari artikel dengan kutipan `[n]`, atau penolakan bila bukti tidak cukup |
| **Hybrid TF-IDF + dense** *(eksploratif)* | Menggabungkan TF-IDF dengan embedding `multilingual-e5-small` memakai RRF |
| **Tanya generatif** *(eksploratif)* | Jawaban dari LLM lokal (Ollama `qwen2.5:3b`), dengan cadangan ekstraktif bila Ollama tidak aktif |
| **API JSON** | `/api/search` dan `/api/tanya` |

---

## 🗂️ Struktur Direktori

```text
stki-final-project/
├── app/                        # Aplikasi web Flask
│   ├── app.py                  # Rute /, /search, /tanya, /document, dan API
│   ├── templates/              # base, index, results, tanya, document
│   └── static/style.css
├── src/                        # Inti sistem dan eksperimen
│   ├── preprocessing.py        # Cleaning, stopword, stemming Sastrawi
│   ├── tfidf.py                # TF-IDF manual dan inverted index
│   ├── search_engine.py        # Indeks, ranking, penjelasan skor
│   ├── mode_pencarian.py       # Tiga mode kata
│   ├── bm25.py, metrics.py     # Pembanding BM25 dan metrik evaluasi
│   ├── eksperimen.py           # Eksperimen tahap 5 (validasi silang, statistik)
│   ├── eksperimen_lanjutan.py  # Analisis kegagalan tahap 6 (eksploratif)
│   ├── rag.py                  # Tanya Berita ekstraktif dan gerbang bukti
│   ├── eksperimen_rag.py       # Kalibrasi dan evaluasi RAG tahap 7
│   ├── rag_pembanding.py       # Pembanding tahap 7 (eksploratif)
│   ├── dense.py                # Chunking, embedding E5, indeks NumPy, RRF
│   ├── hybrid_eval.py          # Evaluasi H5 dan RQ7 dan RQ8
│   ├── rag_generatif.py        # RAG generatif dengan Ollama
│   └── rag_generatif_run.py    # Runner 23 pertanyaan RAG generatif
├── data/
│   ├── processed/indonesia_news_clean.csv  # 500 artikel (Kompas, Tempo, Detik)
│   ├── queries.csv             # 40 query uji terkunci
│   ├── queries_semantik.csv    # 15 query parafrase terkunci
│   ├── query_folds.csv         # Lipatan validasi silang
│   ├── rag_latihan.csv, rag_uji_luar_korpus.csv, rag_ambang.json
│   └── index/                  # stem_cache.json (di-commit); indeks lain tidak di-commit
├── notebooks/                  # 01 EDA, 02 preprocessing, 03 TF-IDF, 04 evaluasi,
│                               # 05 analisis kegagalan, 06 evaluasi RAG
├── results/                    # Hasil eksperimen (CSV dan JSON)
├── docs/                       # Rancangan terkunci dan catatan metodologi
├── tests/                      # Uji otomatis (pytest)
├── weekly_log.md               # Catatan progres per tahap
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan

Semua perintah dijalankan dari **folder proyek**.

```bash
# 1. Pasang dependensi
pip install -r requirements.txt

# 2. Bangun indeks (cepat, karena cache stemming sudah ada)
python -m src.build_index

# 3. Jalankan aplikasi
python -m app.app              # buka http://127.0.0.1:5000

# 4. Jalankan seluruh pengujian
python -m pytest
```

### Untuk fitur eksploratif (opsional)

```bash
# Hybrid (dense): pasang embedding dan bangun indeks dense sekali
pip install sentence-transformers
python -m src.hybrid_eval      # mengunduh model E5 (~0,5 GB) dan membangun indeks dense

# Tanya generatif: pasang Ollama, lalu unduh model
ollama pull qwen2.5:3b
```

Jika indeks dense atau Ollama tidak tersedia, aplikasi tetap berjalan. Mode hybrid jatuh ke TF-IDF, dan Tanya generatif jatuh ke ekstraktif, dengan catatan yang ditampilkan di halaman.

---

## Alur Sistem

1. **Preprocessing**: pembersihan noise portal berita (boilerplate Tempo, dateline Kompas, "Simak video" Detik, URL), case folding, tokenizing, stopword, stemming Sastrawi.
2. **TF-IDF**: `TF = 1 + log10(f)`, `IDF = log10(N/df) + 1`, vektor dinormalisasi L2. Judul dihitung dua kali agar lebih berpengaruh.
3. **Pencarian**: query diproses dengan pipeline yang sama, skor cosine dihitung lewat inverted index.
4. **Tanya Berita**: 5 artikel teratas dinilai kecukupan buktinya. Jika cukup, kalimat bukti diambil dari 3 artikel teratas dengan kutipan. Jika tidak cukup, sistem menolak.

---

## Hasil Ringkas

### Tahap 5: Evaluasi Retrieval (40 query terkunci)

| Perbandingan | Hasil | Status |
|---|---|---|
| P1: model penuh (E3) vs baseline mentah | MAP 0,970 vs 0,979 | Tidak terpenuhi (kenaikan 10% tidak tercapai) |
| P2: TF-IDF vs BM25 | 0,969 vs 0,965 | Tidak ada perbedaan yang terbukti |
| RQ3: stemming pada nama diri | Nama yang berubah turun rata-rata 0,135 | Terjawab (kelompok kecil) |

**Temuan utama:** 27 dari 37 query sudah sempurna, sehingga evaluasi terlalu mudah untuk membedakan metode. Hasil ini bukan bukti bahwa praproses tidak berguna.

### Tahap 7: RAG Ekstraktif dengan Gerbang Bukti

| Hipotesis | Hasil | Status |
|---|---|---|
| H1 penolakan keliru | 0 dari 37 (batas maksimum 3) | Terpenuhi |
| H2 penolakan benar | 14 dari 15 (batas minimum 9) | Terpenuhi |
| H3 kutipan valid | 100% | Terpenuhi |
| H4 kalimat bukti menjawab | 14 dari 20 bernilai 2 (batas 14), satu penilai | Terpenuhi tipis |
| H7 klaim didukung konteks | Tidak dievaluasi | Dilewati |

### Tahap Lanjutan: Dense, Hybrid, dan RAG Generatif

| Hipotesis / pertanyaan | Hasil | Status |
|---|---|---|
| H5 hybrid tidak lebih buruk dari TF-IDF | Selisih −0,009; batas bawah −0,028 (batas −0,02) | Tidak terpenuhi |
| RQ7 dense saja vs TF-IDF | −0,142 | Dense kalah pada query berbasis kata |
| RQ8 query parafrase (15 query) | AP hybrid 0,856 vs TF-IDF 0,707 | Eksploratif, belum diuji signifikansi |
| H6 kutipan valid (RAG generatif) | 14 dari 16 jawaban | Tidak terpenuhi |
| H8 penolakan benar | 3 dari 3 pertanyaan luar korpus | Terpenuhi |

> **Catatan membaca hasil:** pada query berbasis kata, TF-IDF sedikit lebih kuat. Pada query parafrase, hybrid lebih kuat. Keduanya dilaporkan bersama, dan tidak ada yang menjadi klaim kemenangan.

---

## ⚠️ Keterbatasan

- Subset 500 artikel dari 80.472 artikel, diambil dari urutan file (bukan sampel acak).
- Kunci relevansi bersifat leksikal untuk nama diri dan topik, sehingga menguntungkan TF-IDF.
- Satu penilai untuk seluruh penilaian manual.
- Model generatif berukuran 3 miliar parameter, cenderung menolak terlalu sering dan kadang melewatkan kutipan.
- Fitur dense, hybrid, dan generatif bersifat eksploratif dan tidak menggantikan mesin bawaan.

---

## Progres Pengerjaan

Catatan lengkap tiap tahap (tanggal, rincian, temuan, dan keterbatasan) ada di [`weekly_log.md`](weekly_log.md).

| Tahap | Kegiatan | Status |
|-------|----------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | ✅ Selesai |
| 2 | Modul preprocessing teks (Sastrawi) | ✅ Selesai |
| 3 | 40 query uji dan kunci relevansi | ✅ Selesai |
| 4 | TF-IDF, cosine similarity, dan ranking | ✅ Selesai |
| 5 | Eksperimen dan evaluasi retrieval | ✅ Selesai |
| 6 | Analisis kegagalan dan ekspor indeks | ✅ Selesai |
| 7 | RAG ekstraktif dengan gerbang bukti (CRAG-inspired) | ✅ Selesai (H7 tidak dievaluasi) |
| 8 | Aplikasi web Flask, Tanya Berita, dan mode lanjutan | ✅ Selesai |
| 9 | Dense embedding, hybrid RRF, dan RAG generatif (eksploratif) | ✅ Selesai sebagian |
| 10 | Laporan akhir dan demo | ⏳ Belum |

---

## Dataset

- **Sumber:** `final_merge_dataset.csv` (80.472 artikel), diambil 500 baris pertama.
- **Kolom:** `Judul`, `Waktu`, `Link`, `Content`, `tag1`–`tag5`, `source`.
- **Catatan:** format `Waktu` berbeda antar portal. Untuk tampilan, format asli dipertahankan.