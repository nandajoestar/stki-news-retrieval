# Rancangan Query Uji (Tahap 3)

Berkas: `data/queries.csv` (40 query). Pemeriksa otomatis: `python -m src.check_queries`.

## Mengapa 40 query dan bukan 30

Hasil evaluasi (Precision@10, MAP, nDCG) adalah rata-rata dari semua query, jadi sedikit query membuat hasil mudah berubah karena satu dua query yang kebetulan mudah atau sulit. Query juga dipisah menjadi empat jenis supaya tiap jenis dapat dianalisis sendiri. Dengan 30 query, tiap jenis hanya kebagian sekitar 10 atau kurang, terlalu sedikit untuk menjawab RQ3 (stemming pada nama diri). Dengan 40 query, jenis nama diri mendapat 12 query dan jenis lain tetap memadai.

## Komposisi

| Jenis | Jumlah | Tujuan | Kunci relevansi |
|-------|--------|--------|-----------------|
| `peristiwa` | 18 | Menguji kemampuan menemukan satu berita dari deskripsi peristiwa, tanpa judul | Artikel target (dipilih acak, seed 42, proporsi sumber 8 Kompas, 5 Tempo, 5 Detik). Artikel tambahan hanya dimasukkan bila dicek manual |
| `entitas` | 12 | Menguji nama orang, lembaga, dan tempat. 5 query memakai nama yang berubah saat di-stem (Bekasi, Kejagung, Bali, Maluku, Penjaringan) dan 7 lainnya kontrol (stem tetap) | Otomatis: artikel yang memuat kata tersebut pada judul atau isi |
| `topik` | 7 | Menguji topik umum berkata kunci pendek | Otomatis: kata ada di judul atau muncul minimal 2 kali di isi (lihat kolom `aturan_relevansi`) |
| `tanpa_jawaban` | 3 | Menguji perilaku sistem saat korpus tidak memuat topiknya | Tidak ada artikel relevan; kata kunci dibuktikan 0 di korpus |

Query `tanpa_jawaban` dilaporkan terpisah dan **tidak ikut** rata-rata metrik kualitas (rata-rata dihitung pada 37 query yang punya jawaban). Untuk nama diri, gunakan R-Precision atau MAP karena sebagian punya kurang dari 10 artikel relevan, sehingga Precision@10 tidak bisa mencapai 1.

## Aturan penulisan query peristiwa

1. Tidak memuat judul artikel.
2. Tidak menyalin 3 kata berurutan dari judul maupun isi artikel target (dicek otomatis).
3. Boleh memuat nama orang atau tempat, karena pengguna sungguhan juga mencarinya begitu.

## Kolom `data/queries.csv`

| Kolom | Isi |
|-------|-----|
| `query_id` | Q01 sampai Q40 |
| `tipe` | peristiwa, entitas, topik, atau tanpa_jawaban |
| `query` | teks query |
| `target_id` | indeks baris artikel target (hanya jenis peristiwa) |
| `relevan_ids` | ID artikel relevan, dipisah titik koma |
| `n_relevan` | jumlah artikel relevan |
| `aturan_relevansi` | `manual`, `ada:<kata>`, `topik:<kata>`, atau `kosong:<kata>` (gabungan dengan `+`) |
| `kandidat_tambahan` | artikel yang mungkin relevan tetapi belum diverifikasi |
| `status_verifikasi` | `draf` sampai penulis memeriksanya, lalu ubah menjadi `dicek` |
| `catatan` | keterangan |

## Hasil verifikasi

Seluruh query sudah diperiksa penulis dan berstatus `dicek`. Pemeriksa otomatis (`python -m src.check_queries`) dan `pytest` lulus.

- [x] 18 query peristiwa dibaca ulang dan disetujui (draf awal dibantu AI).
- [x] 83 artikel kunci query topik (Q31 sampai Q37) diperiksa satu per satu dan seluruhnya dinyatakan relevan.
- [x] Artikel kandidat pada Q07, Q11, dan Q18 diputuskan:

| Query | Kandidat | Keputusan | Alasan |
|-------|----------|-----------|--------|
| Q07 | 308, 297, 403 | Tidak ditambahkan | Membahas program makan gratis secara umum, tidak menyebut demo di Papua |
| Q11 | 81 | **Ditambahkan** | Peristiwa sama: persetujuan DPR atas abolisi Tom Lembong |
| Q18 | 17 | **Ditambahkan** | Menyatakan pemerintah perlu mengantisipasi dampak perang Iran-Israel |
| Q18 | 315 | Tidak ditambahkan | Fokus evakuasi WNI, bukan antisipasi dampak |
| Q18 | 355 | Tidak ditambahkan | Hanya membahas pertahanan udara Iran |

- [ ] **Kunci file** dengan commit Git sebelum mesin pencari dijalankan pada query ini.

## Pemeriksaan validitas tambahan

Selain pemeriksa otomatis, dilakukan pemeriksaan tambahan:

| Pemeriksaan | Hasil |
|-------------|-------|
| Target peristiwa unik, proporsi sumber 8 Kompas, 5 Tempo, 5 Detik, panjang 175 sampai 443 kata | Lulus |
| Tidak ada artikel lain yang kemiripan n-gram karakternya dengan target 0,45 atau lebih dan belum masuk kunci (tertinggi 0,61, yaitu pasangan 198 dan 81 yang sudah dimasukkan) | Lulus |
| Teks query unik, ID relevan valid dan tanpa duplikat, berkas CSV konsisten | Lulus |
| Kunci nama diri dihitung ulang dari teks mentah | Selisih 1 artikel pada Bekasi, Gerindra, Jokowi, dan Gibran. Keempat artikel (434, 403, 231, 318) hanya menyebut nama itu di tautan promosi Tempo "Pilihan Editor", yang memang dibuang `clean_text`. Kunci dibiarkan **tanpa** artikel tersebut karena nama itu bukan bagian isi berita |
