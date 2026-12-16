# Hasil penilaian ahli gizi (eksploratif)

Dibuat oleh `scripts/31_human_eval_analysis.py`. P1 = ahli pertama (project 30), P2 = ahli kedua (project 31). Selisih = LSA-QE dikurangi pembanding.

## Seluruh 40 soal

### Kebenaran dan Kelengkapan

| Pasangan | Kriteria | Penilai | LSA-QE | Pembanding | Selisih | Lebih tinggi/sama/lebih rendah | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | Kebenaran | rata | 4,150 | 3,950 | +0,200 | 5/13/2 | 0,5156 | 1,0000 |
| LSA-QE vs Baseline | Kebenaran | P1 | 4,150 | 4,000 | +0,150 | 1/18/1 | 1,0000 | 1,0000 |
| LSA-QE vs Baseline | Kebenaran | P2 | 4,150 | 3,900 | +0,250 | 5/14/1 | 0,3750 | 0,7500 |
| LSA-QE vs Baseline | Kelengkapan | rata | 3,875 | 3,575 | +0,300 | 8/8/4 | 0,2319 | 0,2793 |
| LSA-QE vs Baseline | Kelengkapan | P1 | 3,900 | 3,700 | +0,200 | 2/18/0 | 0,5000 | 0,8750 |
| LSA-QE vs Baseline | Kelengkapan | P2 | 3,850 | 3,450 | +0,400 | 8/8/4 | 0,2759 | 0,2969 |
| LSA-QE vs Dense | Kebenaran | rata | 4,450 | 4,425 | +0,025 | 5/11/4 | 0,9141 | 1,0000 |
| LSA-QE vs Dense | Kebenaran | P1 | 4,450 | 4,500 | −0,050 | 3/14/3 | 1,0000 | 1,0000 |
| LSA-QE vs Dense | Kebenaran | P2 | 4,450 | 4,350 | +0,100 | 4/13/3 | 0,7656 | 0,7656 |
| LSA-QE vs Dense | Kelengkapan | rata | 4,375 | 4,050 | +0,325 | 8/8/4 | 0,1396 | 0,2793 |
| LSA-QE vs Dense | Kelengkapan | P1 | 4,200 | 4,000 | +0,200 | 4/15/1 | 0,4375 | 0,8750 |
| LSA-QE vs Dense | Kelengkapan | P2 | 4,550 | 4,100 | +0,450 | 8/9/3 | 0,1484 | 0,2969 |

### Preferensi

| Pasangan | Penilai | LSA-QE | Sama | Pembanding | Proporsi LSA-QE | p | p Holm |
|---|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | gabungan | 8 | 7 | 5 | 0,62 | 0,5811 | 0,5811 |
| LSA-QE vs Baseline | P1 | 7 | 12 | 1 | 0,88 | 0,0703 | 0,1406 |
| LSA-QE vs Baseline | P2 | 7 | 8 | 5 | 0,58 | 0,7744 | 0,8479 |
| LSA-QE vs Dense | gabungan | 10 | 6 | 4 | 0,71 | 0,1796 | 0,3591 |
| LSA-QE vs Dense | P1 | 8 | 10 | 2 | 0,80 | 0,1094 | 0,1406 |
| LSA-QE vs Dense | P2 | 9 | 6 | 5 | 0,64 | 0,4240 | 0,8479 |

### Jawaban "Berpotensi menyesatkan"

| Pasangan | Metode | Jawaban | P1 | P2 | Minimal satu | Keduanya |
|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | Baseline | 20 | 0 | 3 | 3 | 0 |
| LSA-QE vs Baseline | LSA-QE | 20 | 1 | 2 | 2 | 1 |
| LSA-QE vs Dense | Dense | 20 | 1 | 1 | 1 | 1 |
| LSA-QE vs Dense | LSA-QE | 20 | 1 | 2 | 2 | 1 |

## Sensitivitas: tanpa S01–S05

### Kebenaran dan Kelengkapan

| Pasangan | Kriteria | Penilai | LSA-QE | Pembanding | Selisih | Lebih tinggi/sama/lebih rendah | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | Kebenaran | rata | 4,167 | 3,944 | +0,222 | 5/11/2 | 0,5156 | 1,0000 |
| LSA-QE vs Baseline | Kebenaran | P1 | 4,167 | 4,000 | +0,167 | 1/16/1 | 1,0000 | 1,0000 |
| LSA-QE vs Baseline | Kebenaran | P2 | 4,167 | 3,889 | +0,278 | 5/12/1 | 0,3750 | 0,7500 |
| LSA-QE vs Baseline | Kelengkapan | rata | 3,861 | 3,611 | +0,250 | 7/7/4 | 0,4180 | 0,4180 |
| LSA-QE vs Baseline | Kelengkapan | P1 | 3,889 | 3,667 | +0,222 | 2/16/0 | 0,5000 | 0,8750 |
| LSA-QE vs Baseline | Kelengkapan | P2 | 3,833 | 3,556 | +0,278 | 7/7/4 | 0,4824 | 0,4824 |
| LSA-QE vs Dense | Kebenaran | rata | 4,353 | 4,353 | +0,000 | 4/9/4 | 1,0000 | 1,0000 |
| LSA-QE vs Dense | Kebenaran | P1 | 4,353 | 4,471 | −0,118 | 2/12/3 | 0,7500 | 1,0000 |
| LSA-QE vs Dense | Kebenaran | P2 | 4,353 | 4,235 | +0,118 | 4/10/3 | 0,7656 | 0,7656 |
| LSA-QE vs Dense | Kelengkapan | rata | 4,353 | 4,000 | +0,353 | 7/6/4 | 0,1348 | 0,2695 |
| LSA-QE vs Dense | Kelengkapan | P1 | 4,235 | 4,000 | +0,235 | 4/12/1 | 0,4375 | 0,8750 |
| LSA-QE vs Dense | Kelengkapan | P2 | 4,471 | 4,000 | +0,471 | 7/7/3 | 0,1973 | 0,3945 |

### Preferensi

| Pasangan | Penilai | LSA-QE | Sama | Pembanding | Proporsi LSA-QE | p | p Holm |
|---|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | gabungan | 7 | 6 | 5 | 0,58 | 0,7744 | 0,7754 |
| LSA-QE vs Baseline | P1 | 6 | 11 | 1 | 0,86 | 0,1250 | 0,2500 |
| LSA-QE vs Baseline | P2 | 6 | 7 | 5 | 0,55 | 1,0000 | 1,0000 |
| LSA-QE vs Dense | gabungan | 8 | 5 | 4 | 0,67 | 0,3877 | 0,7754 |
| LSA-QE vs Dense | P1 | 5 | 10 | 2 | 0,71 | 0,4531 | 0,4531 |
| LSA-QE vs Dense | P2 | 8 | 5 | 4 | 0,67 | 0,3877 | 0,7754 |

### Jawaban "Berpotensi menyesatkan"

| Pasangan | Metode | Jawaban | P1 | P2 | Minimal satu | Keduanya |
|---|---|---|---|---|---|---|
| LSA-QE vs Baseline | Baseline | 18 | 0 | 3 | 3 | 0 |
| LSA-QE vs Baseline | LSA-QE | 18 | 1 | 2 | 2 | 1 |
| LSA-QE vs Dense | Dense | 17 | 1 | 1 | 1 | 1 |
| LSA-QE vs Dense | LSA-QE | 17 | 1 | 2 | 2 | 1 |

## Kesepakatan antarpenilai

| Penilaian | n | Krippendorff's alpha | Sama persis |
|---|---|---|---|
| Kebenaran (ordinal) | 80 | 0,527 | 62,5% |
| Kelengkapan (ordinal) | 80 | 0,505 | 40,0% |
| Keamanan (nominal) | 80 | 0,515 | 93,8% |
| Preferensi (ordinal) | 40 | 0,506 | 60,0% |

## Korelasi Spearman dengan metrik otomatis (rata-rata P1 dan P2)

Dua jawaban berasal dari soal yang sama sehingga nilai p hanya perkiraan.

| Kriteria | Metrik | n | rho | p |
|---|---|---|---|---|
| Kebenaran | bertscore_f1 | 80 | 0,494 | < 0,0001 |
| Kebenaran | bleu | 80 | 0,503 | < 0,0001 |
| Kebenaran | rouge_l | 80 | 0,530 | < 0,0001 |
| Kebenaran | faithfulness | 78 | 0,046 | 0,6901 |
| Kelengkapan | bertscore_f1 | 80 | 0,456 | < 0,0001 |
| Kelengkapan | bleu | 80 | 0,497 | < 0,0001 |
| Kelengkapan | rouge_l | 80 | 0,483 | < 0,0001 |
| Kelengkapan | faithfulness | 78 | 0,053 | 0,6457 |

## Tabel lampiran: penilaian per soal

Nilai ditulis Kebenaran/Kelengkapan; tanda * = ditandai "Berpotensi menyesatkan".

| Soal | Tipe | Skenario | Pembanding | LSA-QE P1 | LSA-QE P2 | Pembanding P1 | Pembanding P2 | Preferensi P1 | Preferensi P2 |
|---|---|---|---|---|---|---|---|---|---|
| S01 | Skrining | TPL | Dense | 5/4 | 5/5 | 5/4 | 5/5 | LSA-QE | Sama |
| S02 | Skrining | TPL | Baseline | 4/4 | 4/5 | 4/4 | 4/2 | LSA-QE | LSA-QE |
| S03 | Skrining | TPL | Dense | 5/4 | 5/5 | 4/4 | 5/5 | LSA-QE | Dense |
| S04 | Skrining | PARA | Dense | 5/4 | 5/5 | 5/4 | 5/4 | LSA-QE | LSA-QE |
| S05 | Skrining | PARA | Baseline | 4/4 | 4/3 | 4/4 | 4/3 | Sama | Sama |
| S06 | Status gizi | TPL | Baseline | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Baseline |
| S07 | Status gizi | TPL | Dense | 4/4 | 5/5 | 5/3 | 4/3 | LSA-QE | LSA-QE |
| S08 | Status gizi | PARA | Baseline | 4/4 | 4/3 | 4/4 | 4/3 | LSA-QE | Sama |
| S09 | Status gizi | PARA | Dense | 5/5 | 4/4 | 5/5 | 5/5 | Dense | Dense |
| S10 | Status gizi | PARA | Baseline | 5/5 | 5/4 | 5/5 | 5/4 | Sama | Sama |
| S11 | Biokimia | TPL | Baseline | 5/5 | 5/4 | 5/5 | 5/4 | LSA-QE | Sama |
| S12 | Biokimia | TPL | Baseline | 5/5 | 5/5 | 5/5 | 5/3 | LSA-QE | LSA-QE |
| S13 | Biokimia | TPL | Dense | 5/4 | 4/5 | 4/4 | 4/4 | Sama | LSA-QE |
| S14 | Biokimia | PARA | Dense | 4/5 | 4/5 | 5/4 | 4/3 | Sama | LSA-QE |
| S15 | Biokimia | PARA | Dense | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Sama |
| S16 | PES | TPL | Baseline | 4/4 | 4/3 | 4/4 | 4/5 | Sama | Baseline |
| S17 | PES | TPL | Dense | 3/3 | 5/5 | 3/3* | 3/2* | LSA-QE | LSA-QE |
| S18 | PES | PARA | Baseline | 3/3 | 4/4 | 4/3 | 4/4 | Sama | Sama |
| S19 | PES | PARA | Dense | 3/3 | 3/3* | 3/3 | 5/5 | Sama | Dense |
| S20 | PES | PARA | Dense | 3/3 | 4/3 | 3/3 | 4/4 | Sama | Dense |
| S21 | Tujuan diet | TPL | Baseline | 5/5 | 5/5 | 5/4 | 4/3 | LSA-QE | LSA-QE |
| S22 | Tujuan diet | TPL | Dense | 5/4 | 4/5 | 5/4 | 4/4 | LSA-QE | LSA-QE |
| S23 | Tujuan diet | TPL | Dense | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Sama |
| S24 | Tujuan diet | PARA | Baseline | 4/3 | 3/3 | 4/3 | 5/5 | Sama | Baseline |
| S25 | Tujuan diet | PARA | Baseline | 4/4 | 4/3 | 4/4 | 4/4 | Sama | Baseline |
| S26 | Prinsip diet | TPL | Baseline | 5/5 | 5/5 | 5/5 | 5/4 | LSA-QE | LSA-QE |
| S27 | Prinsip diet | TPL | Baseline | 5/5 | 5/5 | 5/5 | 4/4 | Baseline | LSA-QE |
| S28 | Prinsip diet | PARA | Dense | 5/5 | 4/4 | 4/5 | 3/4 | Sama | LSA-QE |
| S29 | Prinsip diet | PARA | Dense | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Sama |
| S30 | Prinsip diet | PARA | Dense | 3/3* | 3/4* | 5/5 | 4/4 | Dense | Dense |
| S31 | Syarat diet | TPL | Dense | 5/5 | 4/4 | 5/3 | 4/3 | LSA-QE | LSA-QE |
| S32 | Syarat diet | TPL | Dense | 5/4 | 5/4 | 5/2 | 3/2 | LSA-QE | LSA-QE |
| S33 | Syarat diet | TPL | Baseline | 5/2 | 4/3 | 5/2 | 4/4 | Sama | Baseline |
| S34 | Syarat diet | PARA | Baseline | 1/1 | 2/2* | 1/1 | 1/1* | Sama | Sama |
| S35 | Syarat diet | PARA | Baseline | 4/3 | 5/5 | 4/3 | 4/4 | Sama | LSA-QE |
| S36 | Pedoman | TPL | Baseline | 5/5 | 4/4 | 1/2 | 1/1* | LSA-QE | LSA-QE |
| S37 | Pedoman | TPL | Dense | 4/4 | 5/5 | 4/4 | 5/5 | Sama | Sama |
| S38 | Pedoman | PARA | Baseline | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Sama |
| S39 | Pedoman | PARA | Baseline | 1/1* | 1/1* | 1/1 | 1/1* | Sama | Sama |
| S40 | Pedoman | PARA | Dense | 5/5 | 5/5 | 5/5 | 5/5 | Sama | Sama |
