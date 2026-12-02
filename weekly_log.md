# Weekly Log Progres Tugas Akhir STKI

Catatan progres proyek Mesin Pencari Berita Indonesia (TF-IDF + Cosine Similarity) per tahap. Setiap tahap diberi tanggal, rincian pekerjaan, temuan penting, dan catatan keterbatasan.

## Ringkasan Tahap

| Tahap | Kegiatan | Tanggal | Status |
|-------|----------|---------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA (`01_eda.ipynb`) | 5 Nov 2026 | Selesai ✅ |
| 2 | Modul preprocessing teks (`preprocessing.py` dengan Sastrawi) dan notebook `02_preprocessing.ipynb` | 1 Des 2026 | Selesai ✅ |
| 3 | 30 query uji dan kunci relevansi (`data/queries.csv`) | - | Berikutnya ⏳ |
| 4 | TF-IDF, cosine similarity, dan fungsi ranking (`tfidf.py`, `search_engine.py`, `03_tfidf_cosine.ipynb`) | - | Belum |
| 5 | Eksperimen (dengan vs tanpa cleaning, stemming, bobot judul, dan BM25) | - | Belum |
| 6 | Analisis kegagalan dan ekspor indeks/model | - | Belum |
| 7 | Aplikasi web Flask dan finalisasi repositori | - | Belum |
| 8 | Laporan akhir dan demo | - | Belum |

> **Catatan konsistensi repositori:** berkas `src/tfidf.py`, `src/build_index.py`, `src/search_engine.py`, dan folder `app/` (Flask) sudah ada di repositori sebagai kerangka awal (ikut ter-commit pada 5 Nov 2026). Namun semuanya **belum diuji, belum didokumentasikan lewat notebook, dan belum dihitung sebagai tahap selesai**. Pengujian dan dokumentasinya dikerjakan pada Tahap 4 (TF-IDF dan ranking) dan Tahap 7 (aplikasi web).

---

## Tahap 1: Inisiasi Proyek, Dataset & Eksplorasi Data (EDA)

**Tanggal:** 5 November 2026  
**Target:** Menyiapkan dataset bersih, membuat struktur repositori, melakukan EDA, dan mencatat pustaka landasan.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Pemotongan dataset.** Dari `final_merge_dataset.csv` (80.472 artikel, 10 kolom) diambil **500 baris pertama** sesuai urutan asli file (bukan sampel acak) untuk menekan beban komputasi. Hasilnya disimpan sebagai `data/processed/indonesia_news_clean.csv` dengan kolom `Judul`, `Waktu`, `Link`, `Content`, `tag1` sampai `tag5`, dan `source`.
2. **Penyiapan repositori.** Membuat struktur folder (`data`, `src`, `app`, `tests`, `notebooks`, `docs`), `README.md`, `requirements.txt` (pandas, numpy, scikit-learn, Sastrawi, Flask, pytest, dan pendukung notebook), serta `.gitignore`.
3. **EDA.** Notebook `notebooks/01_eda.ipynb` (17 bagian) memeriksa kelengkapan data, duplikasi, sebaran sumber dan waktu terbit, panjang dokumen, tag, noise teks, ukuran kosakata, hukum Zipf, kata paling sering, kata khas tiap portal, sparsity matriks TF-IDF, dokumen yang hampir kembar, dan cakupan query uji.
4. **Studi pustaka.** Menetapkan empat rujukan landasan beserta poin yang akan dikutip di laporan akhir:

   | Rujukan | Poin yang dikutip |
   |---------|-------------------|
   | **Salton & Buckley (1988)**, *Information Processing & Management* 24(5) | Skema pembobotan tf × idf dengan normalisasi panjang dokumen sebagai dasar vector space model; landasan konfigurasi TF log, IDF, dan normalisasi L2. |
   | **Tala (2003)**, *A Study of Stemming Effects on Information Retrieval in Bahasa Indonesia* (Universiteit van Amsterdam) | Evaluasi pengaruh stemming pada pencarian berbahasa Indonesia; acuan rancangan uji dengan vs tanpa stemming. |
   | **Adriani dkk. (2007)**, *ACM TALIP* 6(4) | Algoritma confix stripping (dasar Nazief–Adriani) yang melandasi stemmer Indonesia; Sastrawi berbasis pendekatan ini. |
   | **Robertson & Zaragoza (2009)**, *Foundations and Trends in IR* 3(4) | BM25 sebagai pembanding yang kuat bagi model berbasis term. |

   *Nomor halaman dan kutipan spesifik dilengkapi setelah membaca sumber aslinya.*

### Temuan Penting

- Dataset berisi 500 artikel dari tiga portal: Kompas 236 (47,2%), Tempo 139 (27,8%), dan Detik 125 (25,0%), terbit antara 31 Juli 2024 dan 23 Oktober 2025.
- `Judul`, `Waktu`, `Link`, dan `Content` lengkap tanpa nilai kosong. Kolom tag kosong 3,0% (tag1) sampai 58,2% (tag5). Tidak ada link maupun judul yang duplikat.
- Panjang artikel median 295 kata (terpendek 48, terpanjang 1.695). Ada 28 artikel (5,6%) di luar rentang wajar menurut aturan IQR.
- Teks mengandung noise khas portal: boilerplate Tempo (133 artikel), *"Scroll ke bawah untuk melanjutkan membaca"* (123), *"Pilihan Editor"* (101), dateline Kompas (226), dan tag `[Gambas:...]` Detik (55). EDA ini menunjukkan sebagian noise Tempo dan Detik lolos dari pembersihan awal, lalu polanya ditambahkan ke `clean_text`.
- Format kolom `Waktu` berbeda di tiap portal (tiga format), seluruhnya berhasil diseragamkan di notebook. Jam terbit Detik tidak wajar (sekitar 99% berada pada pukul 19.00 sampai 23.59), sehingga jam Detik tidak boleh dipakai sebagai fitur.
- Kosakata menyusut dari 27.219 (teks mentah) menjadi 9.744 term setelah preprocessing penuh. Kemiringan Zipf sekitar -0,75, dan 39,5% term hanya muncul satu kali.
- Matriks TF-IDF berukuran 500 × 9.744 dengan sparsity 98,79%. Rata-rata kemiripan antar dokumen hanya 0,039, dan hanya 9 pasangan yang memiliki cosine ≥ 0,5.
- Query contoh "harga beras naik" mengandung kata `beras` yang tidak muncul sama sekali di korpus, sehingga cocok sebagai uji kasus tanpa hasil.

### Catatan dan Keterbatasan

- Subset 500 baris pertama bukan sampel acak, sehingga hasil eksperimen tidak digeneralisasi ke seluruh 80.472 artikel.
- Topik pemerintahan dan politik dominan (kata `prabowo` muncul di 85 dari 500 artikel), dan sumber tidak seimbang (47% / 28% / 25%).
- Kolom `Waktu` yang sudah diseragamkan hanya ada di notebook dan belum disimpan ke CSV.

---

## Tahap 2: Pengembangan Modul Preprocessing Teks

**Tanggal:** 1 Des 2026  
**Target:** Membangun dan menguji *pipeline* preprocessing teks berbahasa Indonesia yang dipakai bersama oleh pembobotan TF-IDF, mesin pencari, dan aplikasi web.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Modul preprocessing.** `src/preprocessing.py` berisi fungsi `clean_text`, `case_folding`, `tokenize`, `remove_stopwords`, `stem_tokens`, dan fungsi gabungan `preprocess`. Alurnya: cleaning, case folding, tokenizing (huruf minimal 2 karakter), stopword removal, stemming Sastrawi, lalu stopword removal sekali lagi untuk kata dasar yang terlalu umum.
2. **Penanganan kasus khusus.** Pola noise per portal dibuang dengan regex: boilerplate dan *Pilihan Editor* Tempo, dateline Kompas, *Simak video* dan `[Gambas:...]` Detik, kalimat *halaman selanjutnya* dan *Baca selengkapnya*, serta URL. Daftar stopword memakai 123 kata bawaan Sastrawi ditambah 28 kata khusus berita (misalnya `kata`, `ujar`, `sebut`, `jadi`) yang diambil dari analisis *document frequency* pada EDA.
3. **Efisiensi stemming.** Stemmer Sastrawi lambat (puluhan milidetik per kata). Hasil stemming disimpan di cache (`data/index/stem_cache.json`) dan kata unik di-stem paralel lewat `warm_stem_cache`. Build indeks yang semula sekitar 9 menit (terukur pada 1 CPU) turun menjadi kurang dari 1 detik dengan cache.
4. **Pengujian fungsional.** Modul diuji pada notebook `notebooks/02_preprocessing.ipynb` (peragaan tiap langkah, dampak pada korpus, dan 13 uji otomatis yang seluruhnya lulus), serta 5 uji `pytest` di `tests/test_search.py` yang juga menguji pembersihan noise. Jalur stemming paralel juga diuji dengan mode `spawn` (perilaku Windows) dan hasilnya identik dengan stemming biasa.

### Temuan Penting

- Dari teks mentah ke hasil akhir, kosakata menyusut dari 27.219 menjadi 9.744 term (turun 64,2%) dan jumlah token dari 161.988 menjadi 103.303 (turun 36,2%).
- Seluruh 10 pola noise yang dipantau sudah tidak tersisa setelah `clean_text` (0 artikel). Cleaning paling banyak mengurangi teks Tempo (sekitar 8,4% karakter).
- Stopword removal membuang 28,1% token; stemming terutama memangkas kosakata unik.
- **Stemming berlebihan pada nama diri:** 48 dari 1.222 kandidat nama diri berubah, antara lain *Bekasi* menjadi `bekas` (68 kemunculan), *Kejagung* menjadi `jagung`, *Bali* menjadi `bal`, dan *Maluku* menjadi `malu`. Pada query *"pemerintah"*, 39 artikel ikut cocok hanya karena kata `perintah`. Stemmer juga keliru pada kata tertentu, misalnya *penyelidikan* menjadi `lidi`.

### Catatan dan Keterbatasan

- Angka dan kata bertanda hubung terpotong oleh tokenizer (3,3% token mengandung angka dan dibuang), sehingga query seperti "APBN 2025" kehilangan bagian tahunnya.
- Keputusan penanganan nama diri (daftar pengecualian stemming atau tidak) **belum diambil** dan perlu diputuskan sebelum Tahap 5, karena mengubah preprocessing berarti indeks dibangun ulang dan seluruh hasil eksperimen dibandingkan ulang.
- Kualitas stemming Sastrawi belum diukur terhadap data berlabel; evaluasinya direncanakan pada Tahap 5 lewat uji ablation dengan vs tanpa stemming.
