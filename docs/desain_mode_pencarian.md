# Rancangan Mode Pencarian dan Protokol Pengukuran Manfaat (Revisi Dosen)

Dokumen ini ditulis dan di-commit **sebelum** kode mode pencarian dibuat. Isinya tidak boleh diubah berdasarkan hasil uji.

## 1. Latar belakang

Revisi dosen (kolom "saran penerapan" dan "cara mengukur manfaat") meminta tiga hal yang belum ada di aplikasi:
1. Pengguna dapat memilih mode pencarian **kata persis** atau **bentuk dasar**.
2. Perbaikan nama diri (varian E5) dapat dipakai di aplikasi, bukan hanya dalam eksplorasi.
3. Manfaat bagi pengguna diukur, yaitu jumlah pencarian ulang dan keberhasilan menemukan berita yang sama untuk kueri seperti "banjir" dan "kebanjiran".

Butir 3 membutuhkan pengguna sungguhan. Dokumen ini hanya menetapkan protokolnya (bagian 6).

## 2. Mode pencarian (butir 1 dan 2)

Ada tiga mode yang dapat dipilih pada halaman pencarian melalui parameter `mode`:

| Mode | Praproses dokumen dan query | Keterangan |
|------|-----------------------------|------------|
| `dasar` (bawaan) | Cleaning, stopword, stemming Sastrawi | Sama persis dengan mesin produksi E3 yang dievaluasi di tahap 5. Tidak berubah |
| `persis` | Cleaning, stopword, **tanpa** stemming | Sama dengan konfigurasi E4c di tahap 5. Pencocokan kata persis |
| `dasar_lindung` | Sama seperti `dasar`, tetapi nama diri (daftar otomatis dari isi artikel, aturan tahap 6) tidak di-stem | Varian E5 dari tahap 6 |

Aturan:
- Mode `dasar` tidak boleh berubah hasilnya dibanding sebelum tahap ini. Ini dibuktikan oleh tes.
- Setiap mode memakai praproses yang sama untuk dokumen dan query. Tidak ada campuran.
- Daftar nama diri hanya diturunkan dari isi artikel (bukan dari query), sama seperti tahap 6.

## 3. Yang tidak berubah

- `src/rag.py`, `data/rag_ambang.json`, dan seluruh hasil tahap 5 sampai 7 tidak diubah.
- Tanya Berita tetap memakai mode `dasar`. Gerbang kecukupan bukti dikalibrasi pada indeks itu, sehingga mengganti mode untuk Tanya Berita akan membuat ambang tidak berlaku. Ini dicatat sebagai batasan.
- Hasil evaluasi tahap 5 dan 6 tidak dihitung ulang.

## 4. Pengujian (tes T9 sampai T14 di `tests/test_mode.py`)

| Kode | Pengujian | Kriteria |
|------|-----------|----------|
| T9 | Mode `dasar` pada halaman dan API sama dengan `SearchEngine.ranking_penuh` bawaan | Peringkat identik |
| T10 | Mode `persis` menghasilkan token tanpa stemming (mis. "pekerjaan" tetap) | Token sesuai |
| T11 | Mode `dasar_lindung` tidak mengubah "Bekasi" menjadi "bekas" | Token sesuai |
| T12 | Mode tidak dikenal (mis. `mode=xyz`) jatuh ke `dasar` | Status 200, hasil sama dengan `dasar` |
| T13 | Halaman pencarian memuat pilihan ketiga mode | Ada tiga pilihan |
| T14 | Semua tes lama tetap lulus | Ya |

## 5. Pengukuran pada mode (eksploratif)

Untuk kueri "banjir" dan "kebanjiran", dicatat jumlah artikel teratas yang sama antara mode. Ini pengamatan, bukan hipotesis, dan tidak menambah kueri ke `data/queries.csv` yang sudah dikunci.

## 6. Protokol pengukuran manfaat bagi pengguna (butir 3)

**Status:** protokol saja. Pengukuran belum dilakukan dan tidak diklaim.

- **Tujuan:** membandingkan jumlah pencarian ulang dan keberhasilan menemukan berita yang sama untuk kueri "banjir" dan "kebanjiran" pada mode `persis` dan `dasar`.
- **Peserta:** minimal 5 orang, tidak mengetahui hipotesis, dan tidak melihat hasil mode lain sebelum selesai.
- **Tugas:** setiap peserta diminta menemukan satu artikel berita banjir Jakarta tertentu (artikel sasaran ditetapkan sebelum sesi) dengan kueri bebas.
- **Ukuran:** jumlah kueri sampai artikel ditemukan, dan apakah ditemukan (ya atau tidak).
- **Batas:** sampel kecil, tidak representatif. Hasilnya dilaporkan sebagai indikasi awal.

## 7. Komitmen pelaporan

- Semua tes dan pengamatan dilaporkan, termasuk yang tidak sesuai harapan.
- Jika pengukuran pengguna belum dilakukan, laporan menyatakannya sebagai belum dilakukan.

## Catatan Koreksi

(Belum ada.)
