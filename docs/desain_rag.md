# Rancangan RAG Ekstraktif Berbukti (Tahap 7)

Dokumen ini ditulis dan di-commit **sebelum** evaluasi dijalankan pada kueri uji. Isinya, ambang gerbang, dan berkas data yang disebut di sini tidak boleh diubah berdasarkan hasil evaluasi. Koreksi yang benar-benar perlu dilakukan di commit terpisah dengan alasan tertulis.

## 1. Latar belakang dan lingkup

Dosen pengampu menambahkan syarat RAG dan teknologi terbaru. Materi praktikum (P10 dan P11) dipakai sebagai **acuan desain**, kodenya tidak disalin. Lingkup yang dipilih dibuat ramping karena sisa waktu terbatas:

- **Satu metode lanjutan:** evaluator kecukupan bukti terinspirasi CRAG. Self-RAG tidak dipilih karena pencarian berita selalu membutuhkan retrieval, dan GraphRAG tidak dipilih karena butuh pengenalan entitas, UI berat, dan sulit dievaluasi.
- **Retrieval tidak diubah:** TF-IDF produksi (konfigurasi E3 pada Tahap 5) yang dibekukan.
- **Jawaban ekstraktif:** kalimat asli dari artikel beserta kutipan, tanpa LLM. Mode LLM (Ollama) bersifat opsional dan **tidak dievaluasi di tahap ini** (hanya diuji logikanya dengan LLM palsu).
- **Dense embedding dan hybrid** tidak termasuk tahap ini. Alur retrieval dibuat sehingga bagian itu dapat diganti kelak.

## 2. Pertanyaan riset

| Kode | Pertanyaan |
|------|-----------|
| RQ4 | Dapatkah gerbang kecukupan bukti menolak pertanyaan di luar korpus tanpa banyak menolak pertanyaan yang jawabannya ada? |
| RQ5 | Apakah jawaban ekstraktif terikat pada sumbernya (kutipan valid) dan menjawab pertanyaan? |

## 3. Alur sistem (`src/rag.py`)

1. **Retrieval:** pertanyaan masuk ke mesin TF-IDF produksi, diambil **5 artikel teratas**.
2. **Gerbang:** dihitung **cakupan berbobot** pertanyaan (lihat bagian 4). Hasilnya zona **kurang** (ditolak), **ragu** (dijawab dengan peringatan), atau **cukup**.
3. **Kalimat bukti:** dari tiap **3 artikel teratas** diambil satu kalimat (5 sampai 60 kata) dengan jumlah IDF term pertanyaan terbesar; seri dimenangkan kalimat lebih awal. Nomor kutipan [1] sampai [3] mengikuti peringkat artikel, dan seluruh 5 artikel ditampilkan sebagai sumber.
4. **Penolakan:** bila zona "kurang", sistem menolak dan hanya menampilkan artikel terdekat sebagai sumber.
5. **Mode LLM (opsional):** LLM hanya boleh merangkum kalimat bukti, wajib mengutip, boleh menjawab "TIDAK CUKUP". Jawaban dengan kutipan di luar daftar ditolak dan sistem kembali ke jawaban ekstraktif.

**Sinyal kecukupan bukti** (semuanya dihitung dan dilaporkan, hanya satu yang utama):

| Sinyal | Definisi | Peran |
|--------|----------|-------|
| `cakupan_berbobot` | Jumlah bobot term pertanyaan yang muncul di gabungan term 5 artikel teratas dibagi jumlah bobot seluruh term pertanyaan. Bobot = IDF; term **di luar korpus diberi bobot IDF maksimum** karena paling khas | **Utama** |
| `cakupan` | Seperti di atas tanpa pembobotan (varian dari materi praktikum) | Pembanding |
| `skor_top1` | Skor cosine artikel peringkat 1 (gerbang skor ala CineMatch) | Pembanding |

## 4. Kalibrasi ambang (hanya dari kueri latihan)

**Aturan (ditetapkan sebelum dijalankan):** untuk tiap sinyal, `t_lo` = nilai terkecil pada kueri latihan *jawab* (dibulatkan ke bawah, 2 desimal), `t_hi` = nilai terbesar pada kueri latihan *luar korpus* (dibulatkan ke atas, 2 desimal). Bila keduanya terpisah bersih, dipakai satu ambang di tengah. Zona: di bawah `t_lo` ditolak, antara `t_lo` dan `t_hi` dijawab dengan peringatan, di atasnya dijawab.

**Data latihan** (`data/rag_latihan.csv`): 8 pertanyaan berjawaban dan 8 luar korpus. Artikel target tidak beririsan dengan kunci 40 query terkunci, tidak memuat judul, dan tidak menyalin tiga kata berurutan. Topik luar korpus diperiksa nol kemunculan pada teks mentah maupun bentuk hasil stemming.

| Sinyal | Rentang kueri jawab | Rentang kueri luar korpus | Ambang hasil kalibrasi |
|--------|--------------------|--------------------------|------------------------|
| `cakupan_berbobot` (utama) | 0,717 sampai 1,000 | 0,454 sampai 0,678 | **0,6978** (terpisah bersih) |
| `cakupan` | 0,750 sampai 1,000 | 0,500 sampai 0,750 | 0,75 (tumpang tindih) |
| `skor_top1` | 0,183 sampai 0,337 | 0,086 sampai 0,181 | 0,1821 (terpisah tipis) |

Ambang tersimpan di `data/rag_ambang.json` beserta sidik berkas latihan. Pada `cakupan_berbobot` tidak ada zona "ragu" (kedua rentang terpisah), sehingga gerbang bersifat dua zona.

**Koreksi yang dilakukan sebelum penguncian (dilaporkan terbuka):** kalibrasi awal mengungkap satu kueri latihan buatan sendiri yang cacat ("ibu kota negara Australia", kata kunci absennya *canberra* adalah jawabannya, bukan kata dalam pertanyaan). Seluruh kata pertanyaannya ada di korpus sehingga cakupannya 1,0. Kueri itu diganti ("jumlah penduduk kota Canberra") dan pemeriksa data diberi aturan baru: kata kunci absen harus muncul di dalam pertanyaan. Perubahan ini dilakukan pada data latihan, bukan data uji, dan sebelum ambang dikunci.

## 5. Data uji

- **Berjawaban (37):** seluruh query peristiwa, nama diri, dan topik pada `data/queries.csv` (tidak diubah), dipakai apa adanya sebagai pertanyaan.
- **Luar korpus (15):** Q38 sampai Q40 dari `queries.csv` ditambah 12 pertanyaan baru pada `data/rag_uji_luar_korpus.csv` (sidik SHA-256 `16917b56894d9a9def373e0761a8a2db355b42382f6476a94d3ea3bfcc880ca5`, dikunci di kode). Seluruhnya melewati pemeriksaan: kata kunci topik ada di dalam pertanyaan dan nol kemunculan di korpus.
- Hasil retrieval Q38 sampai Q40 sudah pernah dilaporkan pada Tahap 5 (jumlah hasil), tetapi nilai sinyal gerbang untuk ketiganya belum pernah dihitung sebelum penguncian.

## 6. Evaluasi dan hipotesis

Semua dihitung pada sinyal utama `cakupan_berbobot` dengan ambang yang sudah dikunci.

| Kode | Hipotesis | Ambang keberhasilan |
|------|-----------|---------------------|
| H1 | Penolakan keliru pada pertanyaan berjawaban rendah | Paling banyak **3 dari 37** (sekitar 10%) berzona "kurang" |
| H2 | Penolakan benar pada pertanyaan luar korpus | Minimal **9 dari 15** berzona "kurang" |
| H3 | Kutipan valid | **100%** jawaban yang diberikan: nomor ada di daftar sumber, id cocok, dan setiap kalimat bukti muncul persis di artikel yang dikutip (dicek otomatis) |
| H4 | Kalimat bukti utama menjawab pertanyaan | Minimal **14 dari 20** dinilai 2 pada rubrik di bawah |

**Dilaporkan sebagai pembanding (tanpa ambang):** hasil yang sama untuk dua sinyal lain; nilai AUC (peluang sinyal pertanyaan berjawaban lebih tinggi dari luar korpus) tiap sinyal; penolakan benar versi longgar (zona "kurang" atau "ragu"); pembanding "tanpa gerbang" (selalu menjawab, penolakan benar 0); apakah artikel target ada di 3 teratas untuk 18 query peristiwa; dan waktu respons.

## 7. Penilaian manual (H4)

20 jawaban dinilai: 18 query peristiwa ditambah **Q31 dan Q33**. Setelah evaluasi dijalankan, `results/rag_penilaian_manual.csv` berisi templat dengan kolom `nilai` kosong yang diisi oleh penilai (penulis). Yang dinilai adalah **kalimat bukti utama**:

| Nilai | Arti |
|-------|------|
| 2 (didukung) | Kalimat berasal dari artikel yang membahas peristiwa atau topik pertanyaan dan memuat informasi inti yang ditanyakan |
| 1 (sebagian) | Kalimat dari artikel yang tepat atau topik terkait, tetapi hanya konteks dan tidak memuat inti jawaban |
| 0 (tidak didukung) | Kalimat tidak berkaitan dengan pertanyaan, atau dari artikel yang keliru. Jawaban yang ditolak oleh gerbang padahal ada jawabannya juga bernilai 0 |

Rubrik ini ditulis sebelum menilai dan tidak diubah setelahnya.

## 8. Komitmen pelaporan

- Semua pertanyaan, sinyal, dan penilaian dilaporkan, termasuk yang buruk. Ambang tidak disetel ulang setelah melihat hasil uji.
- Bila H1, H2, H3, atau H4 tidak terpenuhi, hasilnya dilaporkan apa adanya.
- Hasil mentah disimpan di `results/rag_*.csv` dan di-commit.

## 9. Keterbatasan yang sudah diketahui

- **Kalibrasi hanya dari 16 kueri**, jadi ambang rapuh, terutama `skor_top1` yang terpisah hanya 0,002.
- **Gerbang berbasis kata tidak dapat menolak pertanyaan yang kata-katanya semua ada di korpus tetapi jawabannya tidak.** Contohnya "ibu kota Australia" (hanya dapat ditangkap oleh pemahaman makna). Kueri uji luar korpus sengaja dibuat dengan kata kunci topik yang absen, sehingga ini adalah **pengujian yang lebih mudah** daripada pertanyaan sungguhan, dan hasilnya harus dibaca demikian.
- Kalimat bukti dipilih dengan tumpang tindih kata, jadi bisa menyajikan kalimat yang memuat kata kunci tetapi bukan inti jawaban.
- Penilaian manual dilakukan satu orang. Kueri berjawaban adalah kueri Tahap 5 yang sebagian berupa satu kata (nama diri), sehingga lebih mirip pencarian daripada pertanyaan.
- Mode LLM, dense embedding, dan hybrid tidak dievaluasi.

## 10. Cara menjalankan

```
python -m src.check_rag_data          # periksa data latihan dan uji
python -m src.eksperimen_rag --cek    # periksa kunci data, ambang, dan sidik
python -m src.eksperimen_rag          # evaluasi penuh, hasil ke results/rag_*.csv
```

`--kalibrasi` hanya dijalankan saat menyiapkan rancangan ini dan tidak boleh dijalankan ulang setelah data latihan dikunci.

## Catatan Koreksi (bertanggal, teks di atas tidak dihapus)

**Koreksi 1 (dicatat setelah evaluasi dijalankan, tanpa mengubah ambang atau hipotesis).** Bagian 5 menyatakan bahwa nilai sinyal gerbang untuk Q38 sampai Q40 belum pernah dihitung sebelum penguncian. Pernyataan itu tidak tepat untuk cakupan tanpa bobot: nilainya (Q38 0,667; Q39 0,500; Q40 0,500) sudah disebut dalam sesi pengerjaan sebelum rancangan ini dikunci. Nilai sinyal utama `cakupan_berbobot` untuk ketiganya (0,526; 0,358; 0,500) tidak dapat dipastikan pernah dilaporkan sebelum penguncian. Angka evaluasi tetap berasal dari `results/rag_sinyal_uji.csv`.

**Koreksi 2.** Pada bagian 6, H1 "3 dari 37 (sekitar 10%)" seharusnya sekitar 8% (3/37 = 8,1%). Batas 3 dari 37 tidak berubah.

**Koreksi 3 (informasi, bukan perubahan hipotesis).** Dua pertanyaan luar korpus berada tipis di bawah ambang: U03 (0,6970) dan U12 (0,6973) terhadap ambang 0,6978, dan satu pertanyaan luar korpus lolos gerbang: U06 "daftar nominasi Grammy Awards" (0,7042, zona cukup). Kata *Grammy* absen dari korpus, tetapi *nominasi* dan *award* ada, sehingga cakupan berbobotnya tinggi. Ini kasus yang sama dengan keterbatasan di bagian 9 dan dilaporkan sebagai satu kesalahan penolakan dari 15.
