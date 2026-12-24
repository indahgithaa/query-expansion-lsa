# Hasil retrieval: Hybrid, Dense, dan LSA-QE pada data uji

Dibuat oleh `scripts/34_hybrid_tables.py` dari `results/33_hybrid_test.json` dan `results/21_dense_comparison.json`. Data uji seed 1–10; nilai terbaik per baris dicetak tebal (median peringkat dan angka kegagalan: lebih kecil lebih baik).

Hybrid = fusi LSA-QE dan Dense dengan Reciprocal Rank Fusion, k = 10, dipilih pada data validasi seed 1–3 (keputusan 2026-12-24 di `reports/DECISIONS.md`). LSA-QE: k = 300, n = 10, γ = 2,0. Dense: `intfloat/multilingual-e5-base`. Analisis fusi bersifat eksploratif.

## Subset bersih C1 (hasil utama)

### Semua skenario (1.894 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3726** | 0,3130 | 0,3124 |
| Recall@1 | **0,2386** | 0,1806 | 0,1589 |
| Recall@3 | **0,4071** | 0,3369 | 0,3791 |
| Recall@5 | **0,5180** | 0,4546 | 0,4810 |
| Recall@10 | **0,6816** | 0,6172 | 0,6278 |
| Recall@20 | **0,8173** | 0,7788 | 0,7782 |
| NDCG@10 | **0,4339** | 0,3712 | 0,3746 |
| Median peringkat | **5,0** | 7,0 | 6,0 |
| Angka kegagalan (peringkat > 10) | **0,3184** | 0,3828 | 0,3722 |

### Skenario TPL (pertanyaan template) (947 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3898** | 0,3167 | 0,3382 |
| Recall@1 | **0,2587** | 0,1837 | 0,1721 |
| Recall@3 | 0,4224 | 0,3537 | **0,4277** |
| Recall@5 | **0,5280** | 0,4572 | 0,5238 |
| Recall@10 | **0,7064** | 0,6082 | 0,6779 |
| Recall@20 | **0,8321** | 0,7846 | 0,8099 |
| NDCG@10 | **0,4535** | 0,3715 | 0,4079 |
| Median peringkat | **5,0** | 7,0 | **5,0** |
| Angka kegagalan (peringkat > 10) | **0,2936** | 0,3918 | 0,3221 |

### Skenario PARA (pertanyaan parafrasa) (947 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3554** | 0,3092 | 0,2866 |
| Recall@1 | **0,2186** | 0,1774 | 0,1457 |
| Recall@3 | **0,3918** | 0,3200 | 0,3305 |
| Recall@5 | **0,5079** | 0,4520 | 0,4382 |
| Recall@10 | **0,6568** | 0,6262 | 0,5776 |
| Recall@20 | **0,8025** | 0,7730 | 0,7466 |
| NDCG@10 | **0,4144** | 0,3709 | 0,3413 |
| Median peringkat | **5,0** | 7,0 | 7,0 |
| Angka kegagalan (peringkat > 10) | **0,3432** | 0,3738 | 0,4224 |

### Uji signifikansi (semua skenario)

| Metrik | Pasangan | Selisih | CI 95% | Lebih baik/buruk/seri | p Holm | Signifikan |
|---|---|---|---|---|---|---|
| MRR | Hybrid vs Dense | +0,0596 | [+0,0480; +0,0713] | 921/561/412 | < 0,0001 | Ya |
| MRR | Hybrid vs LSA-QE | +0,0602 | [+0,0485; +0,0720] | 892/619/383 | < 0,0001 | Ya |
| MRR | LSA-QE vs Dense ¹ | −0,0006 | [−0,0166; +0,0156] | 856/802/236 | 0,3772 | Tidak |
| Recall@5 | Hybrid vs Dense | +0,0634 | [+0,0459; +0,0808] | 208/88/1598 | < 0,0001 | Ya |
| Recall@5 | Hybrid vs LSA-QE | +0,0370 | [+0,0185; +0,0554] | 193/123/1578 | 0,0003 | Ya |
| Recall@10 | Hybrid vs Dense | +0,0644 | [+0,0470; +0,0818] | 204/82/1608 | < 0,0001 | Ya |
| Recall@10 | Hybrid vs LSA-QE | +0,0539 | [+0,0375; +0,0702] | 176/74/1644 | < 0,0001 | Ya |
| Recall@10 | LSA-QE vs Dense ¹ | +0,0106 | [−0,0127; +0,0343] | 270/250/1374 | 0,3805 | Tidak |
| NDCG@10 | Hybrid vs Dense | +0,0627 | [+0,0520; +0,0733] | 654/332/908 | < 0,0001 | Ya |
| NDCG@10 | Hybrid vs LSA-QE | +0,0593 | [+0,0487; +0,0701] | 629/379/886 | < 0,0001 | Ya |
| NDCG@10 | LSA-QE vs Dense ¹ | +0,0034 | [−0,0128; +0,0196] | 624/589/681 | 0,6357 | Tidak |

## Seluruh data uji (pembanding)

### Semua skenario (3.444 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3616** | 0,3057 | 0,3106 |
| Recall@1 | **0,2224** | 0,1742 | 0,1626 |
| Recall@3 | **0,3955** | 0,3333 | 0,3606 |
| Recall@5 | **0,5157** | 0,4451 | 0,4742 |
| Recall@10 | **0,6826** | 0,6095 | 0,6310 |
| Recall@20 | **0,8206** | 0,7692 | 0,7767 |
| NDCG@10 | **0,4259** | 0,3638 | 0,3739 |
| Median peringkat | **5,0** | 7,0 | 6,0 |
| Angka kegagalan (peringkat > 10) | **0,3174** | 0,3905 | 0,3690 |

### Skenario TPL (pertanyaan template) (1.722 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3861** | 0,3113 | 0,3412 |
| Recall@1 | **0,2480** | 0,1812 | 0,1818 |
| Recall@3 | **0,4204** | 0,3449 | 0,4106 |
| Recall@5 | **0,5389** | 0,4472 | 0,5285 |
| Recall@10 | **0,7073** | 0,6109 | 0,6812 |
| Recall@20 | **0,8374** | 0,7758 | 0,8101 |
| NDCG@10 | **0,4512** | 0,3683 | 0,4109 |
| Median peringkat | **5,0** | 7,0 | **5,0** |
| Angka kegagalan (peringkat > 10) | **0,2927** | 0,3891 | 0,3188 |

### Skenario PARA (pertanyaan parafrasa) (1.722 unit)

| Metrik | Hybrid (LSA-QE+Dense) | Dense (embedding) | LSA-QE |
|---|---|---|---|
| MRR | **0,3370** | 0,3002 | 0,2800 |
| Recall@1 | **0,1969** | 0,1672 | 0,1434 |
| Recall@3 | **0,3705** | 0,3217 | 0,3107 |
| Recall@5 | **0,4925** | 0,4431 | 0,4199 |
| Recall@10 | **0,6580** | 0,6080 | 0,5807 |
| Recall@20 | **0,8037** | 0,7625 | 0,7433 |
| NDCG@10 | **0,4005** | 0,3593 | 0,3369 |
| Median peringkat | **6,0** | 7,0 | 7,0 |
| Angka kegagalan (peringkat > 10) | **0,3420** | 0,3920 | 0,4193 |

### Uji signifikansi (semua skenario)

| Metrik | Pasangan | Selisih | CI 95% | Lebih baik/buruk/seri | p Holm | Signifikan |
|---|---|---|---|---|---|---|
| MRR | Hybrid vs Dense | +0,0558 | [+0,0472; +0,0644] | 1731/1015/698 | < 0,0001 | Ya |
| MRR | Hybrid vs LSA-QE | +0,0510 | [+0,0426; +0,0594] | 1600/1159/685 | < 0,0001 | Ya |
| MRR | LSA-QE vs Dense ¹ | +0,0048 | [−0,0075; +0,0169] | 1614/1452/378 | 0,0350 | Tidak |
| Recall@5 | Hybrid vs Dense | +0,0706 | [+0,0572; +0,0836] | 406/163/2875 | < 0,0001 | Ya |
| Recall@5 | Hybrid vs LSA-QE | +0,0415 | [+0,0282; +0,0552] | 372/229/2843 | < 0,0001 | Ya |
| Recall@10 | Hybrid vs Dense | +0,0732 | [+0,0601; +0,0862] | 401/149/2894 | < 0,0001 | Ya |
| Recall@10 | Hybrid vs LSA-QE | +0,0517 | [+0,0398; +0,0636] | 317/139/2988 | < 0,0001 | Ya |
| Recall@10 | LSA-QE vs Dense ¹ | +0,0215 | [+0,0038; +0,0389] | 530/456/2458 | 0,0369 | Ya |
| NDCG@10 | Hybrid vs Dense | +0,0621 | [+0,0541; +0,0700] | 1233/604/1607 | < 0,0001 | Ya |
| NDCG@10 | Hybrid vs LSA-QE | +0,0520 | [+0,0442; +0,0598] | 1126/726/1592 | < 0,0001 | Ya |
| NDCG@10 | LSA-QE vs Dense ¹ | +0,0101 | [−0,0021; +0,0221] | 1189/1074/1181 | 0,0851 | Tidak |

Uji: selisih berpasangan per unit (metode pertama dikurangi kedua), bootstrap berstrata seed|skenario 10.000 kali, Wilcoxon dua sisi, koreksi Holm, signifikan bila p Holm < 0,05 dan CI 95% tidak memuat 0. Pasangan Hybrid berasal dari keluarga uji fusi (5 pasangan, Holm per metrik).

¹ LSA-QE vs Dense berasal dari keluarga uji Dense (3 pasangan; `results/21_dense_comparison.json`), yang tidak menguji Recall@5.
