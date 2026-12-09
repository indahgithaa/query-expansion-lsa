# Perhitungan manual metrik kualitas jawaban

Sumber: `scripts/15_manual_answer_metrics.py`. Unit: qid 63, skenario TPL, seed 2 (data uji), metode LSA-QE, pid `0794e76fecfc07b5`, laporan D029, chunk acuan D029:P0008:C000 (peringkat 1). Konteks generasi = lima chunk teratas: `D029:P0008:C000`, `D029:P0031:C002`, `D029:P0031:C001`, `D029:P0055:C000`, `D029:P0031:C000`.

| Kolom | Isi |
|---|---|
| Pertanyaan | Apa metode skrining status gizi yang direkomendasikan? |
| Jawaban acuan | Strong Kids dan PYMS |
| Jawaban sistem | Berdasarkan konteks yang diberikan, metode skrining status gizi yang digunakan adalah **StrongKidz** (sebagai alat skrining utama untuk anak di rumah sakit) dan **Paediatrics Yorkhill Malnutrition Score (PYMS)** (sebagai pembanding). |

## Tokenisasi (BLEU dan ROUGE-L)

Kedua teks dinormalisasi, diubah ke huruf kecil, dan dipecah menjadi token kata; tanda baca dan markdown terbuang, stopword tidak dihapus.

| Teks | Jumlah token | Token |
|---|---|---|
| Acuan | 4 | strong kids dan pyms |
| Sistem | 29 | berdasarkan konteks yang diberikan metode skrining status gizi yang digunakan adalah strongkidz sebagai alat skrining utama untuk anak di rumah sakit dan paediatrics yorkhill malnutrition score pyms sebagai pembanding |

## BLEU

| n | Jumlah n-gram sistem | Cocok (clipped) | n-gram cocok | Hitungan p_n | p_n |
|---|---|---|---|---|---|
| 1 | 29 | 2 | dan, pyms | 2/29 | 0,0690 |
| 2 | 28 | 0 | - | smoothing: 1/(2 x 28) | 0,0179 |
| 3 | 27 | 0 | - | smoothing: 1/(4 x 27) | 0,0093 |
| 4 | 26 | 0 | - | smoothing: 1/(8 x 26) | 0,0048 |

Panjang sistem c = 29, panjang acuan r = 4. Karena c >= r, BP = 1.

BLEU = BP x exp((1/4) x (ln 0,0690 + ln 0,0179 + ln 0,0093 + ln 0,0048))
 = 1,0000 x exp((1/4) x (-16,7192)) = **0,0153**

Cocok dengan pustaka sacrebleu dan file hasil: 0,0153.

## ROUGE-L

Tabel LCS (baris = token sistem, kolom = token acuan; sel = panjang LCS sampai posisi itu):

| Token sistem | strong | kids | dan | pyms |
|---|---|---|---|---|
| 1. berdasarkan | 0 | 0 | 0 | 0 |
| 2. konteks | 0 | 0 | 0 | 0 |
| 3. yang | 0 | 0 | 0 | 0 |
| 4. diberikan | 0 | 0 | 0 | 0 |
| 5. metode | 0 | 0 | 0 | 0 |
| 6. skrining | 0 | 0 | 0 | 0 |
| 7. status | 0 | 0 | 0 | 0 |
| 8. gizi | 0 | 0 | 0 | 0 |
| 9. yang | 0 | 0 | 0 | 0 |
| 10. digunakan | 0 | 0 | 0 | 0 |
| 11. adalah | 0 | 0 | 0 | 0 |
| 12. strongkidz | 0 | 0 | 0 | 0 |
| 13. sebagai | 0 | 0 | 0 | 0 |
| 14. alat | 0 | 0 | 0 | 0 |
| 15. skrining | 0 | 0 | 0 | 0 |
| 16. utama | 0 | 0 | 0 | 0 |
| 17. untuk | 0 | 0 | 0 | 0 |
| 18. anak | 0 | 0 | 0 | 0 |
| 19. di | 0 | 0 | 0 | 0 |
| 20. rumah | 0 | 0 | 0 | 0 |
| 21. sakit | 0 | 0 | 0 | 0 |
| 22. dan | 0 | 0 | 1 | 1 |
| 23. paediatrics | 0 | 0 | 1 | 1 |
| 24. yorkhill | 0 | 0 | 1 | 1 |
| 25. malnutrition | 0 | 0 | 1 | 1 |
| 26. score | 0 | 0 | 1 | 1 |
| 27. pyms | 0 | 0 | 1 | 2 |
| 28. sebagai | 0 | 0 | 1 | 2 |
| 29. pembanding | 0 | 0 | 1 | 2 |

LCS = 2 (urutan: dan pyms).

P_lcs = LCS / panjang sistem = 2/29 = 0,0690; R_lcs = LCS / panjang acuan = 2/4 = 0,5000.

F_lcs (beta = 1) = 2 x P x R / (P + R) = 2 x 0,0690 x 0,5000 / (0,0690 + 0,5000) = **0,1212**

## BERTScore

Model bert-base-multilingual-cased lapisan 9, tanpa idf dan tanpa rescale. Teks tidak ditokenisasi ulang; tokenizer WordPiece memecahnya menjadi 67 token sistem dan 6 token acuan (di luar [CLS] dan [SEP], yang tetap ikut dalam pencarian maksimum tetapi berbobot 0). Vektor setiap token dinormalisasi sehingga kemiripan kosinus = hasil kali titik. Vektor 768 dimensi tidak ditampilkan karena dihasilkan model.

Recall: setiap token acuan dicocokkan dengan token sistem paling mirip.

| Token acuan | Token sistem paling mirip | Kemiripan |
|---|---|---|
| Strong | Strong | 0,7829 |
| Kids | [CLS] | 0,6746 |
| dan | dan | 0,7483 |
| P | P | 0,7414 |
| ##Y | ##Y | 0,7514 |
| ##MS | [CLS] | 0,6556 |

R_BERT = (0,7829 + 0,6746 + 0,7483 + 0,7414 + 0,7514 + 0,6556) / 6 = **0,7257**

Presisi: setiap token sistem dicocokkan dengan token acuan paling mirip.

| No | Token sistem | Token acuan paling mirip | Kemiripan |
|---|---|---|---|
| 1 | Be | [SEP] | 0,5730 |
| 2 | ##rdas | Kids | 0,4937 |
| 3 | ##arkan | dan | 0,5533 |
| 4 | konte | Strong | 0,5478 |
| 5 | ##ks | Kids | 0,5464 |
| 6 | yang | dan | 0,5823 |
| 7 | diberikan | [SEP] | 0,5764 |
| 8 | , | [SEP] | 0,7013 |
| 9 | metode | dan | 0,6411 |
| 10 | sk | Strong | 0,5779 |
| 11 | ##rinin | Kids | 0,5581 |
| 12 | ##g | dan | 0,6039 |
| 13 | status | Strong | 0,6292 |
| 14 | gi | Kids | 0,6035 |
| 15 | ##zi | Kids | 0,6627 |
| 16 | yang | dan | 0,6581 |
| 17 | digunakan | dan | 0,6160 |
| 18 | adalah | dan | 0,6796 |
| 19 | * | P | 0,5549 |
| 20 | * | Kids | 0,5347 |
| 21 | Strong | Strong | 0,7829 |
| 22 | ##K | Kids | 0,6193 |
| 23 | ##id | ##Y | 0,5321 |
| 24 | ##z | Kids | 0,6651 |
| 25 | * | P | 0,4829 |
| 26 | * | Kids | 0,4736 |
| 27 | ( | Kids | 0,5477 |
| 28 | sebagai | dan | 0,6322 |
| 29 | alat | Kids | 0,6087 |
| 30 | sk | Strong | 0,5182 |
| 31 | ##rinin | ##Y | 0,5226 |
| 32 | ##g | Kids | 0,5753 |
| 33 | utama | Kids | 0,6003 |
| 34 | untuk | dan | 0,6333 |
| 35 | anak | Kids | 0,6420 |
| 36 | di | dan | 0,6290 |
| 37 | rumah | Strong | 0,5714 |
| 38 | sakit | Kids | 0,5606 |
| 39 | ) | [SEP] | 0,6050 |
| 40 | dan | dan | 0,7483 |
| 41 | * | P | 0,4899 |
| 42 | * | ##MS | 0,4829 |
| 43 | Pa | P | 0,5846 |
| 44 | ##edia | ##Y | 0,4627 |
| 45 | ##tric | P | 0,4537 |
| 46 | ##s | Strong | 0,5397 |
| 47 | York | Strong | 0,4687 |
| 48 | ##hill | Kids | 0,5403 |
| 49 | Mal | Kids | 0,4383 |
| 50 | ##nut | Kids | 0,3735 |
| 51 | ##riti | Kids | 0,4315 |
| 52 | ##on | Kids | 0,4884 |
| 53 | Score | Kids | 0,5582 |
| 54 | ( | dan | 0,6214 |
| 55 | P | P | 0,7414 |
| 56 | ##Y | ##Y | 0,7514 |
| 57 | ##MS | ##MS | 0,6429 |
| 58 | ) | ##MS | 0,5698 |
| 59 | * | ##Y | 0,4797 |
| 60 | * | ##MS | 0,4818 |
| 61 | ( | [SEP] | 0,5645 |
| 62 | sebagai | dan | 0,6260 |
| 63 | pe | P | 0,6189 |
| 64 | ##mban | ##Y | 0,5308 |
| 65 | ##ding | Kids | 0,6147 |
| 66 | ) | [SEP] | 0,6348 |
| 67 | . | [SEP] | 0,7667 |

P_BERT = jumlah 38,8014 / 67 = **0,5791**

F_BERT = 2 x 0,5791 x 0,7257 / (0,5791 + 0,7257) = **0,6442** (file hasil: 0,6442).

## Faithfulness

Langkah 1 dan 2 dikerjakan juri LLM (Claude Haiku 5.5, prompt RAGAS 0.4.3): jawaban dipecah menjadi 2 pernyataan, lalu setiap pernyataan diberi vonis 1 (didukung lima chunk konteks) atau 0. Pernyataan dikutip apa adanya dari keluaran juri.

| No | Pernyataan | Vonis |
|---|---|---|
| 1 | Metode skrining status gizi yang digunakan adalah StrongKidz sebagai alat skrining utama untuk anak di rumah sakit. | 1 |
| 2 | Metode skrining status gizi yang digunakan adalah Paediatrics Yorkhill Malnutrition Score (PYMS) sebagai pembanding. | 1 |

Faithfulness = pernyataan didukung / seluruh pernyataan = 2/2 = **1,0000** (file hasil: 1,0000).


## Rekapitulasi ketiga metode pada unit yang sama

| Metode | Peringkat chunk acuan | Faithfulness | BERTScore F1 | BLEU | ROUGE-L |
|---|---|---|---|---|---|
| Baseline | 20 | 1,0000 | 0,6410 | 0,0172 | 0,1333 |
| RM3 | 3 | 1,0000 | 0,6425 | 0,0267 | 0,1250 |
| LSA-QE | 1 | 1,0000 | 0,6442 | 0,0153 | 0,1212 |
