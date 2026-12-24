# Rancangan Aplikasi Web dan Fitur Tanya Berita (Tahap 8)

Dokumen ini ditulis dan di-commit **sebelum** kode tahap 8 dibuat. Isinya tidak boleh diubah berdasarkan hasil uji. Koreksi dicatat sebagai tambahan bertanggal di bagian paling bawah.

## 1. Tujuan

Aplikasi web yang sudah ada (pencarian TF-IDF, Tahap 4 dan 5) ditambah satu fitur: **Tanya Berita**, yaitu menjawab pertanyaan pengguna dengan kalimat asli dari artikel beserta kutipan `[n]`, atau menolak bila bukti tidak cukup. Fitur ini memakai `TanyaBerita` di `src/rag.py` yang sudah dikunci di Tahap 7, tanpa mengubah logika gerbang, ambang, atau kalimat bukti.

## 2. Yang tidak berubah

- Mesin pencari produksi (E3) dan `src/search_engine.py` tidak diubah.
- `src/rag.py`, `data/rag_ambang.json`, dan semua hasil tahap 5 sampai 7 tidak diubah.
- Halaman `/`, `/search`, `/document/<id>`, dan `/api/search` tetap berperilaku sama.

## 3. Rute baru

| Rute | Metode | Perilaku |
|------|--------|----------|
| `/tanya?q=...` | GET | Halaman Tanya Berita. Kosong: tampilkan formulir saja. Ada isi: tampilkan jawaban atau penolakan, lalu daftar sumber |
| `/api/tanya?q=...` | GET | JSON: `pertanyaan`, `ditolak`, `zona`, `alasan`, `jawaban` (nomor, id, kalimat), `sumber` (nomor, id, judul, sumber, waktu, link, skor), `mode` |

Mode bawaan **ekstraktif** (tanpa LLM). Mode LLM tidak diaktifkan di aplikasi pada tahap ini, sehingga aplikasi tidak bergantung pada Ollama atau internet.

## 4. Perilaku yang harus dipenuhi

1. **Jawaban** ditampilkan dengan nomor kutipan `[n]` yang sama dengan daftar sumber di bawahnya, dan setiap sumber memuat tautan ke artikel asli serta ke halaman detail lokal.
2. **Penolakan** (zona kurang) menampilkan alasan dari `TanyaBerita` dan artikel terdekat sebagai sumber, tanpa jawaban. Penolakan tidak boleh disembunyikan dan tidak boleh diganti jawaban karangan.
3. **Peringatan** ditampilkan bila zona "ragu". Tidak ada zona ragu pada ambang yang dikunci, tetapi kode harus tetap menangani zona itu.
4. **Input kosong** tidak menghasilkan error; halaman hanya menampilkan formulir.
5. **Input yang terlalu panjang** (lebih dari 300 karakter) dipotong, dan pemotongan ditampilkan.
6. **Teks artikel di-escape** oleh Jinja (tidak ada HTML dari sumber yang dirender mentah).
7. **Tidak ada pemanggilan jaringan** pada rute `/tanya`.

## 5. Pengujian (sebelum aplikasi dianggap selesai)

Dijalankan dengan Flask test client pada indeks produksi:

| Kode | Pengujian | Kriteria |
|------|-----------|----------|
| T1 | Semua rute lama tetap 200 | Status 200 |
| T2 | `/tanya` tanpa parameter | 200, formulir tampil, tidak ada jawaban |
| T3 | Pertanyaan berjawaban, mis. "polisi di Riau sabu" | Ada jawaban dengan kutipan `[1]`, daftar sumber memuat nomor yang sama |
| T4 | Pertanyaan luar korpus, mis. "harga bitcoin hari ini" | Ditolak, tanpa blok jawaban, alasan tampil |
| T5 | `/api/tanya` untuk T3 dan T4 | JSON valid, `ditolak` sesuai, kutipan valid |
| T6 | Input lebih dari 300 karakter | Dipotong, status 200 |
| T7 | Karakter HTML di input | Tidak dirender sebagai HTML |

Tes otomatis di `tests/test_app.py` mengulang T1 sampai T7. Tes memakai indeks produksi, sehingga bergantung pada `data/index` yang dibangun otomatis.

## 6. Yang tidak dievaluasi

- Kualitas jawaban (sudah dinilai di Tahap 7, tidak diulang).
- Mode LLM, dense embedding, dan hybrid.
- Tampilan di perangkat selain laptop pengembang.

## 7. Komitmen

- Kode tahap 8 hanya boleh mengikuti rancangan ini. Perubahan lingkup dicatat sebagai koreksi bertanggal di bawah.
- Jika ada perilaku yang tidak sesuai rancangan, diperbaiki di kode dan dicatat, bukan rancangannya diubah diam-diam.

## Catatan Koreksi

**Koreksi 1 (dicatat setelah kode dibuat, sebelum evaluasi apa pun).** Tes T2 dan T3 pada rancangan ini memeriksa kata "Jawaban" di seluruh halaman. Kata itu juga muncul di kalimat penjelasan halaman, sehingga pemeriksaan itu keliru (menghasilkan gagal padahal perilakunya benar). Tes diubah untuk memeriksa judul bagian `<h2>Jawaban</h2>` dan `<h3>Sumber</h3>`. Kriteria T2 dan T3 tidak berubah.

**Koreksi 2 (dicatat setelah kode dibuat, berdasarkan pengamatan di browser, sebelum evaluasi apa pun).** Bagian 3 dan 4 menyatakan bahwa daftar sumber menampilkan seluruh artikel hasil pencarian. Ini menyesatkan: jawaban hanya mengutip artikel dengan nomor `[1]` sampai `[k]`, sedangkan artikel lain dalam daftar hanya kemiripan kata. Perubahan: daftar dipisah menjadi "Sumber jawaban" (artikel yang nomornya dikutip dalam jawaban) dan "Artikel lain yang mirip" (sisanya, tanpa klaim bahwa artikel itu mendukung jawaban). Isi jawaban dan kutipan tidak berubah. Tes T8 ditambahkan untuk memeriksa pemisahan ini. Judul bagian `<h3>Sumber</h3>` yang diperiksa T3 berganti menjadi `<h3>Sumber jawaban</h3>`, dan T3 diperbarui mengikutinya. Kriteria T1 sampai T7 tidak berubah.
