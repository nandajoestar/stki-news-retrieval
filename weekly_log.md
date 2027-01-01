# Weekly Log Progres Tugas Akhir STKI

Catatan progres proyek Mesin Pencari Berita Indonesia (TF-IDF + Cosine Similarity) per tahap. Setiap tahap diberi tanggal, rincian pekerjaan, temuan penting, dan catatan keterbatasan.

## Ringkasan Tahap

| Tahap | Kegiatan | Tanggal | Status |
|-------|----------|---------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA (`01_eda.ipynb`) | 5 Nov 2026 | Selesai ✅ |
| 2 | Modul preprocessing teks (`preprocessing.py` dengan Sastrawi) dan notebook `02_preprocessing.ipynb` | 1 Des 2026 | Selesai ✅ |
| 3 | 40 query uji dan kunci relevansi (`data/queries.csv`) | 2 Des 2026 | Selesai ✅ |
| 4 | TF-IDF, cosine similarity, dan fungsi ranking (`tfidf.py`, `search_engine.py`, `03_tfidf_cosine.ipynb`) | 5 Des 2026 | Selesai ✅ |
| 5 | Eksperimen (dengan vs tanpa cleaning, stemming, bobot judul, dan BM25) | - | Berikutnya ⏳ |
| 6 | Analisis kegagalan dan ekspor indeks/model | - | Belum |
| 7 | Aplikasi web Flask dan finalisasi repositori | - | Belum |
| 8 | Laporan akhir dan demo | - | Belum |

> **Catatan konsistensi repositori:** berkas `src/tfidf.py`, `src/build_index.py`, `src/search_engine.py`, dan folder `app/` (Flask) sudah ada di repositori sebagai kerangka awal (ikut ter-commit pada 5 Nov 2026). `tfidf.py` dan `search_engine.py` sudah diverifikasi, diperbaiki, dan didokumentasikan lewat notebook pada Tahap 4 (`build_index.py` hanya membungkus `SearchEngine.build` yang diuji di notebook yang sama). Folder `app/` (Flask) **belum diuji dan belum dihitung sebagai tahap selesai**; pengujian dan dokumentasinya dikerjakan pada Tahap 7.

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

---

## Tahap 3: 40 Query Uji dan Kunci Relevansi

**Tanggal:** 2 Des 2026  
**Target:** Menyusun dan mengunci 40 query uji beserta kunci relevansinya sebelum mesin pencari diuji, agar evaluasi tetap objektif.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Penentuan jumlah dan jenis query.** Dipilih 40 query dalam empat jenis: 18 peristiwa, 12 nama diri, 7 topik umum, dan 3 tanpa jawaban, agar tiap jenis dapat dianalisis terpisah (alasan lengkap di `docs/query_uji.md`).
2. **Pemilihan artikel target.** 18 artikel target dipilih acak dari 461 artikel berpanjang 120 sampai 600 kata, dengan `random_state=42` dan proporsi sumber 8 Kompas, 5 Tempo, dan 5 Detik.
3. **Penulisan query.** Query peristiwa ditulis sebagai deskripsi tanpa judul artikel. Query nama diri memakai 5 nama yang berubah akibat stemming (Bekasi, Kejagung, Bali, Maluku, Penjaringan) dan 7 nama kontrol. Query topik dan query tanpa jawaban memakai kata kunci yang sudah dicek jumlah kemunculannya di korpus. Draf awal disusun dengan bantuan AI, lalu diperiksa dan disetujui penulis.
4. **Kunci relevansi.** Untuk nama diri dan topik, kunci dibuat otomatis dari aturan pada teks asli yang sudah dibersihkan (bukan dari hasil mesin pencari), sehingga tidak condong ke sistem yang diuji. Untuk peristiwa, kunci adalah artikel target ditambah artikel kandidat yang disetujui manual.
5. **Pemeriksa otomatis.** `src/check_queries.py` dan `tests/test_queries.py` memastikan komposisi jenis, tidak ada judul atau salinan 3 kata berurutan dari artikel target, kunci otomatis konsisten dengan aturannya, dan kata pada query tanpa jawaban benar-benar tidak ada di korpus. Seluruh pemeriksaan lulus.
6. **Verifikasi manual.** Penulis memeriksa seluruh 83 artikel kunci query topik (semuanya dinyatakan relevan) dan membaca ulang 18 query peristiwa. Dari 7 artikel kandidat tambahan, 2 ditambahkan (artikel 81 pada Q11 dan artikel 17 pada Q18) dan 5 ditolak.
7. **Pemeriksaan validitas tambahan.** Kunci nama diri dihitung ulang dengan metode berbeda, dan kemiripan seluruh artikel target dengan artikel lain diperiksa. Hasilnya di `docs/query_uji.md`.

### Temuan Penting

- Pemeriksa otomatis langsung menandai 4 query peristiwa yang menyalin 3 kata berurutan dari artikel target pada draf pertama, lalu ditulis ulang sampai lolos.
- Jumlah artikel relevan sangat bervariasi: 4 sampai 25 untuk nama diri, 5 sampai 27 untuk topik, dan 1 sampai 2 untuk peristiwa.
- Empat artikel (434, 403, 231, 318) menyebut nama Bekasi, Gerindra, Jokowi, atau Gibran hanya di tautan promosi Tempo "Pilihan Editor", sehingga tidak dihitung relevan. Ini menunjukkan pentingnya pembersihan noise pada tahap evaluasi, bukan hanya pada indeks.
- Tidak ada artikel lain yang nyaris kembar dengan target (kemiripan n-gram karakter tertinggi 0,61, yaitu pasangan 198 dan 81 yang sudah dimasukkan ke kunci), sehingga kunci satu artikel pada query peristiwa dapat dipertanggungjawabkan.
- Untuk query nama diri, Precision@10 tidak bisa mencapai 1 pada beberapa query karena artikel relevannya kurang dari 10 (misalnya Maluku hanya 4), sehingga evaluasi memakai R-Precision atau MAP.

### Catatan dan Keterbatasan

- Query harus dikunci lewat commit Git sebelum Tahap 4, dan tidak boleh diubah setelah melihat hasil mesin pencari.
- Kunci relevansi nama diri bersifat leksikal (kata muncul di isi artikel), bukan penilaian makna. Kunci topik sudah diperiksa manual untuk artikel yang memuat kata kunci, tetapi artikel relevan yang tidak memuat kata kunci hanya ditinjau lewat daftar sinonim sehingga recall kunci topik mungkin sedikit di bawah sempurna.
- Satu orang menilai relevansi, sehingga belum ada ukuran kesepakatan antar penilai.
- Panjang query berbeda antar jenis (peristiwa berupa kalimat, nama diri hanya satu kata), dan efek jenis query tidak dapat dipisahkan dari efek panjangnya.

*Catatan: berkas `src/check_queries.py` dan `tests/test_queries.py` baru ter-commit pada 5 Des 2026 (commit 36f7383, pesan "week 3 test queries"), setelah commit Tahap 3 pada 4 Des 2026. `data/queries.csv` tidak berubah sejak commit 469829a, sehingga kunci query tetap sama.*

---

## Tahap 4: TF-IDF, Cosine Similarity, dan Fungsi Ranking

**Tanggal:** 5 Des 2026  
**Target:** Memverifikasi implementasi TF-IDF dan cosine similarity secara independen, melengkapi fungsi ranking untuk evaluasi, dan mendokumentasikannya.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Peninjauan kode.** `src/tfidf.py` dan `src/search_engine.py` ditinjau terhadap rumus: TF = 1 + log10(f), IDF = log10(N/df) + 1, normalisasi L2, dan cosine lewat inverted index.
2. **Perbaikan dan penambahan di `search_engine.py`.** Urutan skor seri sebelumnya ditentukan urutan penyisipan, kini deterministik (ID naik) lewat `ranking_penuh`. Ditambahkan `peringkat` (pesimistis untuk skor seri, dibutuhkan metrik evaluasi di Tahap 5), `jelaskan` (kontribusi tiap term pada skor cosine, dipetakan ke kata asli di artikel), dan perlindungan untuk `top_k` nol atau negatif.
3. **Pengujian otomatis.** `tests/test_tfidf.py` (7 uji: rumus IDF, kesamaan inverted index dengan matriks padat, urutan seri, peringkat pesimistis, penjelasan skor, kasus tepi) dan `tests/conftest.py` yang mencegah tes menulis ke cache stemming asli. Total 13 uji lulus.
4. **Notebook dokumentasi.** `notebooks/03_tfidf_cosine.ipynb` berisi hitung manual pada korpus mini, statistik model, verifikasi independen, fungsi ranking, penjelasan skor, kasus tepi, kinerja, dan keterbatasan. Notebook ini tidak membaca `data/queries.csv`.

### Temuan Penting

- Matriks dokumen-term berukuran 500 × 9.784 dengan 59.275 entri non-nol (kepadatan 1,21%), rata-rata 118,5 term unik per artikel, dan nilai IDF 1,369 sampai 3,699.
- Verifikasi independen lulus: norma L2 seluruh vektor = 1, IDF cocok dengan rumus, 500 vektor dokumen sama dengan hitung ulang numpy (selisih 8,3e-17), dan skor cosine inverted index sama dengan perkalian matriks (1,1e-16) maupun `cosine_similarity` scikit-learn (2,8e-16) pada 100 query.
- Setiap artikel yang dipakai utuh sebagai query menemukan dirinya di peringkat 1 dengan skor 1 (500 dari 500). Lewat judul saja 494 dari 500; keenam kegagalan semuanya adalah pasangan berita yang membahas peristiwa atau isu yang sama.
- Pencarian rata-rata 0,20 ms per query (persentil 95 sebesar 0,31 ms) dan indeks dibangun 0,48 detik dengan cache stemming. Tidak ada skor seri di batas top-10 pada 250 query uji kinerja.
- Query kosong, simbol, angka, stopword, atau seluruhnya di luar korpus menghasilkan hasil kosong, dan kata di luar korpus pada query campuran diabaikan.
- Mesin mencocokkan kata, bukan makna: *polisi* dan *kepolisian* menghasilkan top-10 yang sama (10 dari 10, berkat stemming), tetapi sinonim *tewas* dan *meninggal* hanya beririsan 1. Query *penipuan online* membawa artikel judi online karena kata *online* menyumbang skor terbesar.

### Catatan dan Keterbatasan

- Query uji (`data/queries.csv`) tidak dibaca maupun dijalankan pada tahap ini; baru dijalankan pertama kali di Tahap 5.
- Pengujian memakai korpus mini, kalimat contoh, dan artikel itu sendiri sebagai query. Hasilnya membuktikan implementasi benar secara matematis, tetapi belum mengukur kualitas relevansi pencarian.
- Skor pada query kalimat bebas rendah (sekitar 0,1 sampai 0,2) karena hanya sebagian kecil kata yang sama dengan artikel.
- Pembobotan judul dua kali dan bentuk TF log masih keputusan awal; keduanya diuji lewat ablation di Tahap 5.

---

## Tahap 5: Eksperimen

**Tanggal:** 10 Des  
**Target:** Membandingkan konfigurasi pencarian pada 40 query terkunci sesuai rancangan yang di-commit sebelum eksperimen, dan melaporkan hasilnya apa adanya.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Kode dan pengujian.** Ditambahkan `src/bm25.py` (BM25 manual), `src/metrics.py` (AP, P@k, Recall, R-Precision, nDCG, RR), dan `src/eksperimen.py` (validasi silang, bootstrap, uji Wilcoxon, koreksi Holm). `preprocessing.py` dan `tfidf.py` diberi opsi untuk mematikan komponen dan mengganti bentuk TF tanpa mengubah perilaku lama. Total 41 uji pytest lulus.
2. **Rancangan dikunci sebelum eksperimen.** `docs/desain_eksperimen.md` dan `data/query_folds.csv` di-commit (ed92698) sebelum eksperimen dijalankan. Sidik SHA-256 `queries.csv` tertanam di kode, dan program menolak berjalan bila sidik tidak cocok.
3. **Konfigurasi.** Tujuh konfigurasi TF-IDF (baseline E0, bertahap E1 sampai E3, dan tiga ablation), enam kombinasi TF-IDF (bobot judul dan bentuk TF), sembilan kombinasi BM25 (k1 dan b), serta BM25 baku sebagai pembanding.
4. **Validasi silang.** 37 query berjawaban dibagi 5 lipatan berstrata menurut jenis (seed 42). Parameter dipilih pada empat lipatan dan diukur pada satu lipatan sisanya, sehingga tidak ada query yang menyetel parameternya sendiri. Dua perbandingan utama (P1 dan P2) diuji dengan bootstrap, Wilcoxon, dan koreksi Holm.
5. **Pelaksanaan.** `python -m src.eksperimen` dijalankan sekali (4 detik); hasil mentah ada di `results/` (11 berkas) dan dianalisis di `notebooks/04_evaluasi.ipynb`.

### Temuan Penting

- **P1 tidak terpenuhi.** MAP model penuh (E3) 0,970 vs baseline mentah (E0) 0,979, selisih relatif −1,0% (selang kepercayaan 95% −4,2% sampai +1,6%, p Holm 0,96). Kriteria kenaikan 10% dengan p < 0,05 tidak tercapai.
- **P2: tidak ada perbedaan yang terbukti.** TF-IDF dengan validasi silang 0,969 vs BM25 0,965 (+0,4%, selang −0,5% sampai +2,0%, p Holm 0,93).
- **Efek langit-langit.** 27 dari 37 query sempurna pada E0 dan E3, seluruh 18 query peristiwa mendapat AP 1,0, dan hanya 11 dari 37 query yang AP-nya berbeda antar konfigurasi. Evaluasi ini terlalu mudah untuk membedakan metode.
- **Efek stemming berlawanan arah.** Menurunkan AP query nama diri (E3 0,944 vs E0 0,998) tetapi menaikkan AP query topik (0,936 vs 0,893), sehingga rata-rata keseluruhan tampak datar.
- **RQ3 terjawab.** Stemming menurunkan AP nama diri yang kata dasarnya berubah rata-rata 0,135 (Penjaringan 0,44, Maluku 0,13, Bekasi 0,11) dibanding 0,000 pada nama kontrol (selang kepercayaan −0,29 sampai −0,02). Kejagung dan Bali tidak terdampak karena tidak ada artikel yang memuat kata *jagung* maupun *bal*.
- **Parameter.** Pilihan parameter pada tiap lipatan berganti-ganti, dan selisih MAP antar sembilan kombinasi BM25 hanya 0,008. TF mentah konsisten lebih buruk daripada TF logaritmik.
- **Query tanpa jawaban** tidak menghasilkan hasil kosong: "harga beras naik" 83 hasil, "harga bitcoin hari ini" 43 hasil, dan "satelit dan roket" 1 hasil (kata *meroket* di-stem menjadi *roket*).

### Catatan dan Keterbatasan

- Hasil P1 **tidak berarti** praproses tidak berguna: evaluasi terlalu mudah (efek langit-langit), dan kunci relevansi nama diri dan topik bersifat leksikal sehingga agak melingkar bagi sistem berbasis kata dan berpotensi merugikan stemming.
- Sampel kecil (37 query, 500 artikel), selang kepercayaan lebar, satu penilai, dan panjang query berbeda antar jenis.
- Selain P1 dan P2, semua perbandingan (bertahap, ablation, grid parameter, per jenis, RQ3) bersifat eksploratif tanpa klaim signifikansi.
- Rancangan tidak diubah setelah eksperimen dan tidak ada query atau konfigurasi yang dibuang.
- Dateline Kompas tidak terhapus di indeks produksi; pengaruhnya pada skor tidak diukur terpisah.
- Satu uji kode sebelum eksperimen kebetulan memakai kata yang sama dengan query tanpa jawaban Q40. Hal ini tidak memengaruhi rancangan karena query tanpa jawaban hanya dilaporkan deskriptif.

---

## Tahap 6: Analisis Kegagalan dan Ekspor

**Tanggal:** 10 Des
**Target:** Menelusuri penyebab query yang tidak sempurna pada Tahap 5, menguji satu perbaikan yang diusulkan, dan memastikan repositori dapat dijalankan cepat pada clone baru.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Analisis kegagalan.** 11 query yang tidak sempurna ditelusuri dengan `SearchEngine.jelaskan`. Artikel di luar kunci yang berada di atas artikel relevan diklasifikasikan menjadi tabrakan stem, semua kata cocok, dan sebagian kata cocok. Kunci relevansi (`queries.csv`) tidak diubah.
2. **Uji diagnostik stopword *jakarta*.** Stopword itu dilepas sementara di notebook untuk menjelaskan kegagalan Q36. Sistem produksi tidak diubah.
3. **Varian eksploratif E5 (nama diri dilindungi dari stemming).** Ditambahkan `daftar_nama_diri` dan opsi `lindungi` pada `preprocess_config`, serta `src/eksperimen_lanjutan.py`. Aturan daftar (muncul minimal 3 kali, minimal 90% berhuruf kapital di tengah kalimat, dari isi artikel) ditetapkan sebelum dijalankan dan tidak disetel. Total 44 uji pytest lulus.
4. **Ekspor.** Cache stemming (`data/index/stem_cache.json`, 14.380 kata, sekitar 300 KB) kini ikut di-commit lewat pengecualian di `.gitignore`.
5. **Dokumentasi.** `docs/analisis_lanjutan.md` dan `notebooks/05_analisis_kegagalan.ipynb`.

### Temuan Penting

- **Dua kelemahan sistem yang terbukti.** (1) Tabrakan stem pada nama diri: Bekasi dengan *bekas*, Maluku dengan *malu*, Penjaringan dengan *jaring* dan *jaringan*. (2) Stopword khusus `jakarta` membuat query "kampanye pilkada Jakarta" diproses menjadi "kampanye pilkada"; bila stopword itu dilepas, AP Q36 naik dari 0,626 menjadi 0,677 tanpa merugikan query lain.
- **Kelemahan kunci relevansi.** Pada Q32 ("kasus korupsi"), dari 15 artikel di luar kunci yang berada di atas artikel relevan, 6 memuat kedua kata query dan beberapa tampak membahas kasus korupsi. Pada Q34, sebagian selisih baseline adalah artefak kunci. Kunci yang dibuat dari kemunculan kata terlalu sempit.
- **Keuntungan praproses nyata pada sebagian query.** Pada Q35, stopword removal membuang kata *lalu* sehingga berita lalu lintas padat turun peringkatnya.
- **Varian E5.** MAP 0,988 dibanding E3 0,970 (selisih +0,018, selang kepercayaan 0,000 sampai 0,047, p = 0,068): memperbaiki ketiga nama yang dirugikan (AP kembali 1,0), tidak ada query yang memburuk (4 menang, 0 kalah, 33 seri), dan keuntungan pada query topik terjaga. Dari 1.222 kata yang dilindungi, 48 akan berubah bila di-stem.
- **Masalah ekspor yang diperbaiki.** Cache stemming sebelumnya diabaikan `.gitignore`, sehingga clone baru harus menunggu stemming ulang beberapa menit. Dengan cache di-commit, build indeks pada clone baru sekitar setengah detik.

### Catatan dan Keterbatasan

- Seluruh analisis tahap ini **post-hoc dan eksploratif**; tidak menggantikan hasil pra-rancangan Tahap 5.
- E5 dirancang setelah melihat hasil dan diuji pada query yang sama yang memperlihatkan masalahnya, sehingga perbaikan pada ketiga nama itu tidak mengejutkan. Daftar yang dilindungi juga menjaring kata institusi dan kata biasa (misalnya *kehutanan*, *perindustrian*, *bersyarat*) yang kerugiannya tidak terukur oleh query uji.
- **E5 tidak diadopsi.** Sistem dibekukan agar notebook 02 sampai 04, hasil Tahap 5, dan aplikasi tetap konsisten. Perbaikan stopword `jakarta` dan daftar nama diri dicatat sebagai saran pengembangan.
- Kumpulan query yang lebih sulit (parafrase dan sinonim) tidak dikerjakan karena keterbatasan waktu; dicatat sebagai saran pengembangan.

---

## Tahap 7: RAG Ekstraktif Berbukti dengan Gerbang Kecukupan Bukti

**Tanggal:** 20 Des
**Target:** Menguji apakah gerbang kecukupan bukti (terinspirasi CRAG) dapat menolak pertanyaan di luar korpus tanpa menolak pertanyaan yang jawabannya ada, dengan jawaban ekstraktif yang terikat kutipan.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Kode.** `src/rag.py` (gerbang, kalimat bukti, kutipan, mode LLM opsional yang hanya diuji dengan LLM palsu), `src/check_rag_data.py`, dan `src/eksperimen_rag.py`. Total 62 tes lulus.
2. **Rancangan dikunci sebelum evaluasi.** `docs/desain_rag.md` dan data latihan serta uji luar korpus di-commit (`7ef8858`) sebelum evaluasi dijalankan. Sidik berkas uji dikunci di kode.
3. **Kalibrasi gerbang** hanya dari 16 pertanyaan latihan (8 berjawaban, 8 luar korpus). Ambang cakupan berbobot 0,6978 disimpan di `data/rag_ambang.json`.
4. **Evaluasi** pada 37 pertanyaan berjawaban dan 15 pertanyaan luar korpus (Q38 sampai Q40 dan 12 pertanyaan baru).
5. **Penilaian manual kalimat bukti** oleh satu penilai (penulis), 20 baris, rubrik 0/1/2.
6. **Pembanding eksploratif** di `results/rag_pembanding.csv` dan `notebooks/06_evaluasi_rag.ipynb`, dibuat setelah evaluasi tanpa mengubah ambang atau hipotesis.
7. **Koreksi bertanggal** di `docs/desain_rag.md`: klaim Q38 sampai Q40 dikoreksi dan kesalahan H1 (8%, bukan 10%) diperbaiki. Teks asli tidak dihapus.

### Hasil

| Hipotesis | Hasil | Status |
|---|---|---|
| H1 penolakan keliru | 0 dari 37 (batas maksimum 3) | Terpenuhi |
| H2 penolakan benar | 14 dari 15 (batas minimum 9) | Terpenuhi |
| H3 kutipan valid | 100% | Terpenuhi |
| H4 kalimat bukti menjawab | 14 dari 20 bernilai 2 (batas minimum 14) | Terpenuhi tipis |

**Pembanding (eksploratif, tanpa ambang):**
- AUC: cakupan berbobot 1,000; cakupan tanpa bobot 0,996; skor top-1 0,908.
- Penolakan benar versi longgar (kurang atau ragu): cakupan berbobot 14 dari 15, cakupan tanpa bobot 11 dari 15, skor top-1 13 dari 15.
- Tanpa gerbang (selalu menjawab): 37 dari 37 berjawaban dijawab, 0 dari 15 luar korpus ditolak.
- Artikel target ada di 3 teratas untuk 18 dari 18 pertanyaan peristiwa.
- Latensi mode ekstraktif rata-rata 2,24 ms, p95 3,43 ms.

### Catatan dan Keterbatasan

- Uji luar korpus memakai kata kunci yang memang tidak ada di korpus, sehingga lebih mudah daripada pertanyaan sungguhan. Gerbang berbasis kata tidak dapat menolak pertanyaan yang kata-katanya ada di korpus tetapi jawabannya tidak.
- Satu pertanyaan luar korpus lolos gerbang: U06 "daftar nominasi Grammy Awards" (kata *nominasi* dan *award* ada di korpus). Dua pertanyaan lain (U03 dan U12) berada kurang dari 0,001 di bawah ambang.
- Ambang berasal dari 16 pertanyaan kalibrasi. Celah antara kelompok berjawaban dan luar korpus sangat sempit, sehingga ambang rapuh.
- H4 dinilai satu penilai. Q11 dan Q17 adalah kasus batas; jika salah satunya turun menjadi 1, H4 gagal. Hasil ini dilaporkan apa adanya.
- Mode LLM dan dense embedding tidak dievaluasi pada tahap ini.

---

## Tahap 8: Aplikasi Web dan Fitur Tanya Berita

**Tanggal:** 20 Des  
**Target:** Menambahkan fitur Tanya Berita ke aplikasi web tanpa mengubah mesin produksi atau ambang RAG yang sudah dikunci.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Rancangan dikunci sebelum kode.** `docs/desain_aplikasi.md` (commit terpisah, sebelum kode). Memuat rute, perilaku yang harus dipenuhi, dan tujuh pengujian T1 sampai T7.
2. **Rute baru.** `/tanya` (halaman) dan `/api/tanya` (JSON), keduanya memakai `TanyaBerita` di `src/rag.py` dengan ambang dari `data/rag_ambang.json`, mode ekstraktif.
3. **Halaman dan navigasi.** `app/templates/tanya.html` menampilkan jawaban dengan nomor kutipan, sumber dengan tautan ke artikel asli dan halaman detail, serta penolakan dengan alasannya. Tautan "Tanya Berita" ditambahkan di bilah atas.
4. **Pengujian.** `tests/test_app.py` memuat tujuh pengujian sesuai rancangan. Total 73 tes lulus.
5. **Pengecekan manual.** Halaman pencarian diuji di browser dengan kueri "banjir jakarta" dan menampilkan 10 hasil dengan skor dan tag.

### Temuan Penting

- Semua rute lama tetap berperilaku sama (T1 lulus). Mesin produksi dan ambang tidak berubah.
- Jawaban dan penolakan dihasilkan oleh logika yang sama dengan evaluasi Tahap 7, sehingga kualitasnya tidak dinilai ulang di tahap ini.
- Format tanggal sumber berbeda antar portal (Kompas dan Detik). Ini belum diseragamkan di tampilan.

### Catatan dan Keterbatasan

- Tiga pengujian (T2, T3, T4) awalnya memeriksa kata "Jawaban" yang juga muncul di kalimat penjelasan halaman. Pemeriksaannya diperbaiki menjadi judul bagian, dan koreksi ini tercatat di `docs/desain_aplikasi.md`. Kriteria tidak berubah.
- Mode LLM dan dense embedding tidak diaktifkan di aplikasi.
- Notebook dokumentasi untuk tahap 8 tidak dibuat; bukti tahap ini adalah pengujian otomatis dan pengecekan browser.

## Tahap 9: Dense Embedding, Hybrid, dan RAG Generatif

**Tanggal:** 1 Januari
**Target:** Menguji apakah dense embedding (multilingual-e5-small), hybrid dengan RRF, dan RAG generatif dengan Ollama (qwen2.5:3b) memberi manfaat dibanding TF-IDF produksi.
**Status:** Selesai sebagian ✅ (H7 tidak dievaluasi)

### Rincian Pekerjaan
1. Rancangan dikunci sebelum kode: `docs/desain_mode_pencarian.md` (mode pencarian), `docs/desain_dense_rag.md` (dense, hybrid, dan RAG). Query parafrase dikunci di `data/queries_semantik.csv`.
2. Modul dense (chunking 180 kata dengan overlap 40, indeks NumPy, RRF k = 60) dengan 11 tes.
3. Evaluasi retrieval pada 37 query terkunci (H5, RQ7) dan 15 query parafrase (RQ8, eksploratif).
4. RAG generatif dengan Ollama untuk 23 pertanyaan, dengan pemeriksaan kutipan otomatis dan penolakan.
5. Mode pencarian `persis`, `dasar`, dan `dasar_lindung` di aplikasi, dengan rancangan terkunci dan tes T9 sampai T13.

### Hasil
| Hipotesis | Hasil | Status |
|---|---|---|
| H5 hybrid tidak lebih buruk dari E3 | selisih −0,009, batas bawah −0,028 (batas −0,02) | Tidak terpenuhi |
| H6 kutipan valid | 14 dari 16 jawaban; 2 tanpa kutipan (Q03, Q10) | Tidak terpenuhi |
| H7 klaim didukung konteks | tidak dievaluasi | Dilewati |
| H8 penolakan benar | 3 dari 3 pertanyaan luar korpus | Terpenuhi |

Hasil eksploratif: dense saja kalah dari E3 (RQ7, −0,142). Pada 15 query parafrase, rata-rata AP hybrid 0,856 dibanding TF-IDF 0,707 (RQ8).

### Temuan
- Hybrid lebih baik pada query parafrase, tetapi sedikit lebih buruk pada 40 query berbasis kata. Keduanya dilaporkan bersama.
- 12 dari 16 jawaban RAG hanya berisi penanda kutipan `[1]` tanpa isi. Secara formal kutipannya valid, tetapi ukuran H6 tidak cukup menangkap kelemahan ini.
- 4 pertanyaan berjawaban (Q02, Q11, Q14, Q31) ditolak LLM padahal artikel relevannya ada di konteks. Penolakan keliru ini tidak diukur sebagai hipotesis.
- Gerbang RAG cenderung terlalu ketat. Penolakan benar pada luar korpus tidak boleh dibaca sebagai kemampuan mengenali pertanyaan di luar korpus saja.

### Catatan dan Keterbatasan
- Dense dan hybrid di aplikasi belum dipasang. Aplikasi hanya memakai mode TF-IDF (tiga mode kata) dan Tanya Berita ekstraktif. Ini sengaja dijaga karena H5 tidak terpenuhi.
- Evaluasi RAG memakai model 3 miliar parameter. Hasilnya bisa berbeda dengan model yang lebih besar.
- Pertanyaan luar korpus memakai kata kunci yang absen dari korpus, sehingga lebih mudah daripada pertanyaan sungguhan.
- Penilaian manusia untuk H7 tidak dilakukan karena keterbatasan waktu.
- Satu penilai untuk semua penilaian manual yang dilakukan.

