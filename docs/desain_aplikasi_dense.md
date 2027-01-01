# Rancangan Pemasangan Dense, Hybrid, dan RAG Generatif ke Aplikasi (Tahap 9b)

Dokumen ini ditulis dan di-commit **sebelum** kode pemasangan dibuat. Isinya tidak boleh diubah berdasarkan hasil uji.

## 1. Latar belakang

Hasil evaluasi (`docs/desain_dense_rag.md`) menunjukkan: hybrid tidak memenuhi H5 pada 40 query terkunci, tetapi unggul pada 15 query parafrase (eksploratif). RAG generatif memenuhi H8 dan tidak memenuhi H6. Karena itu fitur ini dipasang sebagai **pilihan tambahan yang diberi label eksploratif**, bukan sebagai bawaan. Mode bawaan aplikasi tidak berubah.

## 2. Perubahan

### a. Pencarian: mode "Hybrid" (tambahan)
- Pilihan keempat di halaman pencarian: *Hybrid TF-IDF + dense (eksploratif)*.
- Hasil = RRF(ranking TF-IDF mode `dasar`, ranking dense), k = 60, tanpa bobot.
- Ranking dense memakai `IndeksDense` dari `data/index/dense/` dan embedder `multilingual-e5-small`.
- Cuplikan dan tautan sama dengan mode lain.
- Halaman menampilkan keterangan: "Mode eksploratif. Pada 40 query uji, mode ini tidak lebih baik dari TF-IDF (H5 tidak terpenuhi)."

### b. Tanya Berita: pilihan mesin jawaban
- Pilihan baru: *Ekstraktif (bawaan)* dan *Generatif (Ollama, eksploratif)*.
- Mode generatif memakai `src/rag_generatif.jawab` dengan konteks hybrid dan model `qwen2.5:3b`.
- Jika Ollama tidak aktif, atau indeks dense tidak tersedia, jawaban otomatis kembali ke ekstraktif, dan halaman menampilkan catatan alasannya.
- Halaman menampilkan keterangan bahwa jawaban generatif bisa memakan 10 sampai 20 detik, dan bahwa kutipan tidak dijamin lengkap (H6 tidak terpenuhi).

### c. API
- `/api/search?mode=hybrid` dan `/api/tanya?mesin=generatif` ikut tersedia. Nilai tidak dikenal jatuh ke bawaan.

## 3. Yang tidak berubah
- Mesin TF-IDF produksi (E3) dan tiga mode kata.
- Gerbang Tanya Berita ekstraktif (`src/rag.py`) dan `data/rag_ambang.json`.
- Semua hasil tahap 5 sampai 9. Tidak ada evaluasi ulang.
- Mode bawaan halaman pencarian tetap `dasar`.

## 4. Ketergantungan saat demo
- Mode hybrid membutuhkan `data/index/dense/` (dibuat oleh `python -m src.hybrid_eval`) dan model E5 yang sudah diunduh.
- Mode generatif membutuhkan Ollama aktif dengan `qwen2.5:3b`.
- Jika salah satu tidak tersedia, aplikasi tetap berjalan dan menampilkan catatan. Aplikasi tidak pernah gagal total karena ketergantungan ini.

## 5. Pengujian (tes T14 sampai T19 di `tests/test_app_dense.py`)

| Kode | Pengujian | Kriteria |
|------|-----------|----------|
| T14 | Halaman pencarian memuat empat pilihan mode, termasuk hybrid | Empat `<option>` |
| T15 | Mode hybrid dengan embedder dan indeks palsu menghasilkan hasil, sumber sesuai RRF | Peringkat = RRF(TF-IDF, dense) |
| T16 | Mode hybrid tanpa indeks dense tersedia jatuh ke mode `dasar` dengan catatan | Status 200, catatan tampil |
| T17 | Tanya Berita mesin generatif dengan LLM palsu mengembalikan jawaban dengan kutipan | Jawaban tampil, sumber tampil |
| T18 | Tanya Berita mesin generatif dengan LLM gagal kembali ke ekstraktif dengan catatan | Catatan "tidak aktif" tampil |
| T19 | Tes lama T1 sampai T13 tetap lulus (kecuali T13 yang jumlah pilihannya berubah dari 3 menjadi 4, dicatat di bagian 6) | Lulus |

Semua tes memakai embedder palsu dan LLM palsu; tidak ada unduhan dan tidak ada Ollama.

## 6. Perubahan uji T13
Tes T13 sebelumnya memeriksa tiga pilihan mode. Karena pilihan hybrid ditambahkan, tes ini diubah menjadi memeriksa empat pilihan. Ini perubahan yang disengaja dan sudah tercatat di rancangan ini sebelum kode dibuat.

## 7. Komitmen pelaporan
- Pemasangan ini dilaporkan sebagai fitur eksploratif. Hasil H5 dan H6 tidak berubah.
- Di laporan, pemasangan ini disebut sebagai hasil implementasi, bukan bukti keunggulan.
- Jika indeks dense atau Ollama tidak tersedia saat demo, itu dilaporkan sebagai keterbatasan demo, bukan kegagalan sistem.

## Catatan Koreksi
(Belum ada.)
