# Analisis Lanjutan Tahap 6 (Post-hoc dan Eksploratif)

Dokumen ini menjelaskan analisis yang dikerjakan **setelah** hasil Tahap 5 diketahui. Karena itu seluruh isinya berstatus **eksploratif** dan tidak boleh menggantikan hasil pra-rancangan Tahap 5 (`docs/desain_eksperimen.md`, hasil di `results/`).

## 1. Analisis kegagalan

Query yang tidak sempurna pada Tahap 5 ditelusuri satu per satu dengan `SearchEngine.jelaskan`. Setiap artikel yang berada di atas artikel relevan terakhir tetapi tidak ada di kunci diklasifikasikan menjadi:

| Kategori | Arti |
|----------|------|
| tabrakan stem | Artikel cocok hanya lewat bentuk kata lain yang distem ke term yang sama (misalnya *bekas* untuk query *Bekasi*) |
| semua kata cocok | Artikel memuat seluruh kata query dalam bentuk aslinya. Kemungkinan kunci relevansi yang terlalu sempit |
| sebagian kata cocok | Artikel hanya memuat sebagian kata query |

Klasifikasi ini alat bantu membaca hasil, bukan penilaian relevansi. **Kunci relevansi (`queries.csv`) tidak diubah**, termasuk bila ada artikel yang tampak relevan tetapi tidak ada di kunci. Artikel semacam itu hanya dicatat sebagai temuan tentang keterbatasan kunci.

## 2. Varian E5: nama diri dilindungi dari stemming

Tahap 5 menunjukkan stemming merugikan nama diri yang kata dasarnya berubah (RQ3). Varian E5 menguji perbaikannya: model penuh E3 ditambah daftar kata yang **tidak di-stem**.

**Aturan yang ditetapkan sebelum dijalankan dan tidak disetel:**
- Daftar dibuat otomatis dari **isi artikel** (bukan dari query uji) oleh `daftar_nama_diri`: kata (huruf kecil) yang muncul minimal 3 kali di tengah kalimat dan minimal 90% di antaranya diawali huruf kapital, kecuali singkatan seluruhnya kapital dan stopword.
- Hanya satu varian (E5) yang diuji sebagai perbaikan yang diusulkan. Nilai 3 dan 0,9 sama dengan analisis di `notebooks/02_preprocessing.ipynb`. Terpisah dari itu, satu uji **diagnostik** (melepas stopword `jakarta` sementara) dilakukan di notebook untuk menjelaskan penyebab kegagalan Q36. Hasilnya hanya untuk penjelasan dan bukan varian yang direkomendasikan.
- Metrik sama dengan Tahap 5. Hasil dibandingkan dengan E3, E4c (tanpa stemming), dan E0 memakai selang kepercayaan bootstrap yang sama.

**Status:** eksploratif, dirancang setelah melihat hasil, dan dievaluasi pada query yang sama yang memperlihatkan masalahnya. Perbaikan pada nama yang terdampak karena itu tidak mengejutkan. Yang diukur adalah apakah ada kerugian di tempat lain.

**Keputusan:** E5 **tidak diadopsi** ke sistem produksi. Sistem dibekukan agar notebook 02 sampai 04, hasil Tahap 5, dan aplikasi tetap konsisten. E5 dilaporkan sebagai perbaikan yang diusulkan.

## 3. Ekspor dan reproduksi

Cache stemming (`data/index/stem_cache.json`, sekitar 300 KB) ikut di-commit. Tanpa cache itu, build indeks pertama pada clone baru memerlukan stemming ulang ribuan kata unik selama beberapa menit; dengan cache hanya sekitar setengah detik. Indeks (`search_index.pkl`) sengaja tidak di-commit karena bergantung pada versi Python dan dibangun ulang dengan cepat.

## 4. Cara menjalankan

```
python -m src.eksperimen_lanjutan     # menghasilkan results/lanjutan_*.csv
```

Analisis dan visualisasinya ada di `notebooks/05_analisis_kegagalan.ipynb`.
