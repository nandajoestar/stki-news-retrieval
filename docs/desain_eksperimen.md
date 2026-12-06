# Rancangan Eksperimen Tahap 5

Dokumen ini ditulis dan di-commit **sebelum** eksperimen dijalankan pada `data/queries.csv`. Isinya tidak boleh diubah berdasarkan hasil eksperimen. Jika ada koreksi yang benar-benar perlu, lakukan di commit terpisah dengan alasan tertulis, dan catat di `weekly_log.md`.

## 1. Pertanyaan riset

| Kode | Pertanyaan | Dijawab oleh |
|------|-----------|--------------|
| RQ1 | Seberapa besar peningkatan kualitas ranking bila pembersihan noise, stopword, stemming, dan bobot judul ditambahkan ke TF-IDF dasar? | Perbandingan utama P1, uji bertahap, dan ablation |
| RQ2 | Apakah TF-IDF menyaingi BM25 pada korpus berita berukuran kecil ini? | Perbandingan utama P2 |
| RQ3 | Seberapa besar stemming pada nama diri menurunkan kualitas untuk query nama diri? | Analisis nama diri berubah vs kontrol |

## 2. Data dan penguncian

- **Query:** 40 query pada `data/queries.csv`. Metrik kualitas dihitung pada **37 query yang punya jawaban** (18 peristiwa, 12 nama diri, 7 topik). Tiga query tanpa jawaban dilaporkan terpisah secara deskriptif dan tidak masuk rata-rata.
- **Sidik SHA-256** `queries.csv` (akhir baris dinormalkan ke LF):
  `70f3fa87206a7488a24fc909b33ad9b9eff038e6eedaceee6c8f485fe5e32256`
  Program eksperimen menolak berjalan bila sidik ini tidak cocok, bila ada query yang belum berstatus `dicek`, atau bila `data/query_folds.csv` tidak sama dengan hasil pembuatan ulang (seed 42). Periksa dengan `python -m src.eksperimen --cek-kunci`.
- **Korpus:** 500 artikel pada `data/processed/indonesia_news_clean.csv`.
- **Relevansi:** biner, sesuai kolom `relevan_ids`.

## 3. Konfigurasi

Semua konfigurasi memproses teks dokumen dengan cara yang sama seperti `SearchEngine.build`: judul diulang `w` kali lalu ditempel di depan isi, kemudian diproses utuh. Query diproses dengan komponen yang sama dengan dokumennya.

| Nama | Cleaning | Stopword | Stemming | Bobot judul (w) | Model |
|------|----------|----------|----------|-----------------|-------|
| E0 (baseline) | tidak | tidak | tidak | 1 | TF-IDF |
| E1 | ya | ya | tidak | 1 | TF-IDF |
| E2 | ya | ya | ya | 1 | TF-IDF |
| E3 (model penuh) | ya | ya | ya | 2 | TF-IDF |
| E4a | tidak | ya | ya | 2 | TF-IDF |
| E4b | ya | tidak | ya | 2 | TF-IDF |
| E4c | ya | ya | tidak | 2 | TF-IDF |

TF-IDF memakai TF = 1 + log10(f), IDF = log10(N/df) + 1, normalisasi L2. Pembanding BM25 memakai praproses penuh dan w = 2.

**Ruang parameter (grid) yang disetel:**
- TF-IDF (praproses penuh): bobot judul w ∈ {1, 2, 3} dan bentuk TF ∈ {log, mentah}, total 6 kombinasi.
- BM25 (praproses penuh, w = 2): k1 ∈ {1,2; 1,5; 2,0} dan b ∈ {0,5; 0,75; 1,0}, total 9 kombinasi.
- **BM25 baku** (tanpa penyetelan): k1 = 1,2 dan b = 0,75, dilaporkan sebagai pembanding.

## 4. Penyetelan parameter: validasi silang

Agar skor parameter yang disetel tidak terlalu optimis, penyetelan dan pengukuran memakai query yang berbeda:

1. 37 query dibagi **5 lipatan berstrata menurut jenis query** dengan seed 42 (`data/query_folds.csv`; ukuran 8, 8, 7, 7, 7).
2. Untuk tiap lipatan, parameter dipilih dari kombinasi dengan **AP rata-rata tertinggi pada empat lipatan lainnya**. Jika seri, dipilih kombinasi yang lebih awal pada urutan grid di atas.
3. Parameter terpilih diukur pada lipatan yang tersisa. Setiap query dinilai tepat satu kali dengan parameter yang tidak pernah melihatnya.
4. Skor akhir (`TFIDF_CV` dan `BM25_CV`) dihitung dari 37 hasil pengukuran itu. Konfigurasi grid yang dipilih tiap lipatan dicatat untuk melihat kestabilannya.

Parameter yang dipakai aplikasi akhir boleh dipilih dari seluruh 37 query, tetapi **skornya tidak dilaporkan** sebagai kemampuan sistem.

## 5. Metrik

Per query, lalu dirata-ratakan: **AP** (rata-rata menjadi MAP), P@5, P@10, Recall@10, R-Precision, nDCG@10 (relevansi biner), dan RR (rata-rata menjadi MRR).

- **Metrik utama: MAP.** Metrik lain bersifat pendukung.
- Dokumen relevan yang tidak ditemukan dihitung nol pada AP.
- P@10 tidak dapat mencapai 1 bila jumlah dokumen relevan kurang dari 10 (query peristiwa hanya punya 1 sampai 2). Untuk jenis itu, bacalah MAP, RR, dan nDCG.
- Urutan seri skor ditentukan ID naik, dan seri di batas peringkat sangat jarang (lihat notebook 03).

## 6. Perbandingan utama dan kriteria

Hanya dua perbandingan yang diperlakukan sebagai pengujian hipotesis. Keduanya memakai AP per query pada 37 query.

| Kode | Perbandingan | Kriteria keberhasilan |
|------|--------------|----------------------|
| P1 | E3 (model penuh, tanpa penyetelan) vs E0 (baseline) | Kenaikan MAP relatif minimal 10% **dan** p < 0,05 setelah koreksi Holm |
| P2 | TFIDF_CV vs BM25_CV | Tidak ada ambang; dilaporkan arah dan besar selisihnya |

**Uji statistik:** selisih AP berpasangan per query, selang kepercayaan 95% dengan bootstrap antar query (10.000 resampel, seed 42), uji Wilcoxon signed-rank dua sisi, dan koreksi Holm untuk dua perbandingan utama. Tabel menang, kalah, dan seri per query disertakan.

Perbandingan lain (uji bertahap E0→E1→E2→E3, ablation E4a, E4b, E4c, serta E2, dan seluruh konfigurasi grid) bersifat **eksploratif**: dilaporkan dengan selang kepercayaan tetapi tanpa klaim signifikansi.

## 7. Analisis tambahan yang direncanakan

- **Per jenis query:** rata-rata metrik untuk peristiwa, nama diri, dan topik.
- **RQ3:** untuk tiap query nama diri, selisih AP akibat stemming (E3 dikurangi E4c). Dibandingkan antara 5 nama yang berubah saat di-stem (Bekasi, Kejagung, Bali, Maluku, Penjaringan) dan 7 nama kontrol, dengan selisih rata-rata dan selang kepercayaan bootstrap. Ukuran kelompok sangat kecil sehingga ini hanya indikasi.
- **Tanpa jawaban:** jumlah hasil dan skor teratas yang dikembalikan, beserta posisinya dibanding skor teratas query yang punya jawaban.

## 8. Komitmen pelaporan

- Semua konfigurasi dan semua 40 query dilaporkan, termasuk yang hasilnya buruk. Tidak ada konfigurasi atau query yang dibuang setelah melihat hasil.
- Jika P1 tidak memenuhi kriteria, hasilnya dilaporkan apa adanya.
- Hasil mentah (per query dan per konfigurasi) disimpan di folder `results/` dan di-commit.

## 9. Hal yang sudah diketahui sebelum eksperimen

- **Data kecil:** 37 query berjawaban membuat uji statistik berdaya rendah. Selisih kecil kemungkinan tidak terbukti nyata, dan itu akan ditulis sebagai keterbatasan.
- **Kunci peristiwa sempit:** hanya 1 sampai 2 artikel relevan per query, sehingga berita lain yang sebenarnya pantas tetap dihitung salah.
- **Kunci nama diri dan topik bersifat leksikal** (kata muncul di artikel), bukan penilaian makna.
- **Dateline Kompas tidak terhapus di indeks produksi.** Pola pembuangnya terkunci di awal teks, sedangkan `SearchEngine.build` menempelkan judul di depan isi. Eksperimen meniru indeks produksi apa adanya, jadi kondisi ini ikut terukur (kata kota dan "kompas" pada dateline tetap ada kecuali sudah termasuk stopword).
- **Query tanpa jawaban bisa tetap mengembalikan hasil** karena stemming. Pada uji kode, kata *roket* ternyata cocok dengan kata *meroket* di satu artikel. Catatan "hasil seharusnya kosong" pada `queries.csv` berlaku untuk pencocokan kata mentah, bukan untuk indeks yang di-stem.
- **Satu penilai** untuk seluruh kunci relevansi, dan panjang query berbeda antar jenis sehingga efek jenis dan panjang tidak terpisahkan.
- **E0 tetap memakai tokenizer yang membuang angka dan huruf tunggal** serta menyertakan judul satu kali, jadi "baseline mentah" bukan teks tanpa pemrosesan sama sekali.

## 10. Cara menjalankan

```
python -m src.eksperimen --cek-kunci    # periksa kunci dan lipatan
python -m src.eksperimen                # jalankan eksperimen, hasil ke results/
```

Hasil dianalisis dan divisualkan di `notebooks/04_evaluasi.ipynb`.
