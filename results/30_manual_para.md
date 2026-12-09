# Perhitungan manual retrieval skenario PARA (qid 63, seed 2, data uji)

Laporan D029, tipe pertanyaan Skrining, chunk acuan `P0008:C000`; indeks BM25 laporan ini berisi 115 chunk.

## Pemilihan parafrasa

SHA-256("2|63") = `52ef5931efbe40c754a89d0f5d0cecb9ea55ef488553bcbe6047e5d89fe16f81`. Delapan byte pertama `52ef5931efbe40c7` sebagai bilangan bulat *big-endian* = 5.976.093.301.554.430.151; 5.976.093.301.554.430.151 mod 6 = **5**. Karena unit berasal dari data uji, kalimat diambil dari daftar parafrasa pengujian tipe Skrining indeks 5 (dihitung dari 0).

| Skenario | Pertanyaan |
|---|---|
| TPL | Apa metode skrining status gizi yang direkomendasikan? |
| PARA | Alat penapis status gizi apa yang disarankan dipakai? |

## *Preprocessing* dan Baseline

Pertanyaan dinormalisasi, di-*tokenize*, dan stopword dihapus. Bobot Baseline = jumlah kemunculan *term*. Kolom idf dan BM25 mengacu pada indeks laporan ini; BM25 dihitung pada chunk acuan.

**TPL**: token ['metode', 'skrining', 'status', 'gizi', 'direkomendasikan']

| Term | Bobot | Di kosakata LSA | idf | BM25 chunk acuan | Bobot x BM25 |
|---|---|---|---|---|---|
| metode | 1 | ya | 2,8241 | 0,0000 | 0,0000 |
| skrining | 1 | ya | 2,5374 | 2,4504 | 2,4504 |
| status | 1 | ya | 2,6718 | 0,0000 | 0,0000 |
| gizi | 1 | ya | 0,7388 | 0,0000 | 0,0000 |
| direkomendasikan | 1 | ya | - | 0,0000 | 0,0000 |

Skor Baseline chunk acuan = 2,4504

**PARA**: token ['alat', 'penapis', 'status', 'gizi', 'disarankan', 'dipakai']

| Term | Bobot | Di kosakata LSA | idf | BM25 chunk acuan | Bobot x BM25 |
|---|---|---|---|---|---|
| alat | 1 | ya | 3,8155 | 0,0000 | 0,0000 |
| penapis | 1 | tidak | - | 0,0000 | 0,0000 |
| status | 1 | ya | 2,6718 | 0,0000 | 0,0000 |
| gizi | 1 | ya | 0,7388 | 0,0000 | 0,0000 |
| disarankan | 1 | ya | - | 0,0000 | 0,0000 |
| dipakai | 1 | ya | - | 0,0000 | 0,0000 |

Skor Baseline chunk acuan = 0,0000


## RM3 pada pertanyaan PARA

Umpan balik: 3 chunk teratas Baseline, bobot softmax skor Baseline.

| Chunk umpan balik | Skor Baseline | alpha |
|---|---|---|
| P0031:C002 | 6,4522 | 0,6214 |
| P0032:C000 | 5,4696 | 0,2326 |
| P0010:C000 | 5,0032 | 0,1459 |

20 *term* teratas P(t|R) dinormalisasi ulang, lalu diinterpolasi dengan lambda = 0,5: w_t = lambda x count_q(t)/\|q\| + (1 - lambda) x P'(t\|R).

| Term | P(t\|R) | P'(t\|R) | Bobot akhir |
|---|---|---|---|
| gizi | 0,0601 | 0,1234 | 0,1450 |
| nilai | 0,0440 | 0,0904 | 0,0452 |
| skrining | 0,0426 | 0,0874 | 0,0437 |
| tinggi | 0,0357 | 0,0733 | 0,0367 |
| strongkidz | 0,0341 | 0,0699 | 0,0350 |
| kejadian | 0,0255 | 0,0525 | 0,0262 |
| menduga | 0,0255 | 0,0525 | 0,0262 |
| antropometri | 0,0201 | 0,0414 | 0,0207 |
| badan | 0,0174 | 0,0358 | 0,0179 |
| alat | 0,0170 | 0,0350 | 0,1008 |
| anak | 0,0170 | 0,0350 | 0,0175 |
| balita | 0,0170 | 0,0350 | 0,0175 |
| diare | 0,0170 | 0,0350 | 0,0175 |
| ndp | 0,0170 | 0,0350 | 0,0175 |
| penelitian | 0,0170 | 0,0350 | 0,0175 |
| pyms | 0,0170 | 0,0350 | 0,0175 |
| sakit | 0,0170 | 0,0350 | 0,0175 |
| sensitivitas | 0,0170 | 0,0350 | 0,0175 |
| spesifisitas | 0,0170 | 0,0350 | 0,0175 |
| status | 0,0116 | 0,0238 | 0,0952 |

Bobot *term* pertanyaan yang tidak masuk 20 teratas: dipakai = 0,0833, disarankan = 0,0833, penapis = 0,0833

## LSA-QE pada pertanyaan PARA

Token yang ada di kosakata LSA (5): ['alat', 'status', 'gizi', 'disarankan', 'dipakai']. Centroid = rata-rata vektor *term* tersebut; 10 *term* dengan cosine tertinggi (bukan token pertanyaan) dipilih. Bobot ekspansi = gamma x \|q\| x cos / jumlah cos = 2,0 x 6 x cos / 4,8331.

| Term ekspansi | Cosine | Bobot | BM25 chunk acuan |
|---|---|---|---|
| anak | 0,5610 | 1,3930 | 1,6686 |
| skrining | 0,5605 | 1,3917 | 2,4504 |
| mengidentifikasi | 0,5230 | 1,2985 | 0,0000 |
| malnutrisi | 0,5035 | 1,2501 | 4,1473 |
| buruk | 0,4585 | 1,1384 | 0,0000 |
| menilai | 0,4579 | 1,1370 | 0,0000 |
| pembahasan | 0,4518 | 1,1218 | 0,0000 |
| mendeteksi | 0,4467 | 1,1090 | 0,0000 |
| memiliki | 0,4352 | 1,0806 | 0,0000 |
| berdasarkan | 0,4350 | 1,0800 | 0,0000 |

## Peringkat chunk acuan: TPL dibandingkan dengan PARA

| Metode | Peringkat TPL | RR TPL | Peringkat PARA | RR PARA | Skor chunk acuan (PARA) |
|---|---|---|---|---|---|
| Baseline | 20 | 0,0500 | 43 | 0,0233 | 0,0000 |
| RM3 | 3 | 0,3333 | 6 | 0,1667 | 0,7091 |
| LSA-QE | 1 | 1,0000 | 5 | 0,2000 | 10,9189 |

Semua peringkat sama dengan `results/04_test_runs.jsonl`.

Baseline PARA: skor chunk acuan 0, sedangkan 37 chunk bernilai positif. Chunk bernilai 0 berurutan menurut pengidentifikasinya (pengurutan stabil), sehingga peringkat 43 ditentukan oleh urutan pengidentifikasi, bukan oleh skor.
