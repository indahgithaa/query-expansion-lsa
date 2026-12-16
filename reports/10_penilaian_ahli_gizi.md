# Pengolahan Penilaian Ahli Gizi

Dokumen ini menjelaskan cara penilaian ahli gizi diolah, kode programnya, hasilnya, dan draf kalimat untuk skripsi. Nomor subbab, tabel, dan kode program mengikuti draf per 2026-12-16. Bagian dalam kurung siku `[...]` perlu diisi penulis.

## 1. Ringkasan

| Komponen | Keterangan |
|---|---|
| Penilai | 2 ahli gizi (P1 dan P2), masing-masing menilai seluruh 40 soal |
| Objek | 40 soal, 80 jawaban; LSA-QE vs Baseline 20 soal, LSA-QE vs Dense 20 soal |
| Sebaran soal | 5 soal untuk setiap tipe pertanyaan; tiap pasangan 10 TPL dan 10 PARA |
| Penyamaran | Jawaban diberi label A dan B; nama metode tidak ditampilkan; LSA-QE menjadi A pada 10 dari 20 soal tiap pasangan |
| Kriteria | Kebenaran (1–5), Kelengkapan (1–5), Keamanan Klinis (Aman / Berpotensi menyesatkan), Preferensi (A / B / Sama), Catatan (opsional) |
| Media | Label Studio, satu project untuk setiap ahli |
| Waktu pengisian | P1: 11 dan 15 Desember 2026; P2: 12 Desember 2026 |
| Sifat | Analisis tambahan (eksploratif), bukan bagian keluarga uji utama |

P1 memakai dua akun Label Studio (S01–S05 akun 16, S06–S40 akun 20) karena lupa akun pertamanya. Orangnya sama, sehingga jumlah ahli tetap dua.

RM3 tidak dinilai ahli karena memperoleh MRR terendah pada subset bersih (0,2801) dan untuk membatasi beban ahli menjadi 80 jawaban.

## 2. Berkas dan cara menjalankan

| Berkas | Isi |
|---|---|
| `results/31_human_eval_project30.json`, `results/31_human_eval_project31.json` | Ekspor asli Label Studio untuk P1 dan P2 |
| `results/26_human_eval_pairs_tasks.json` | 40 soal yang diunggah ke Label Studio |
| `results/26_human_eval_pairs_key.csv` | Kunci label A/B ke nama metode (tidak diberikan kepada ahli) |
| `results/26_human_eval_pairs_instructions.html` | Petunjuk dan rubrik |
| `scripts/31_human_eval_analysis.py` | Kode pengolahan |
| `results/31_human_eval_ratings.csv` | Data rapi: satu baris per jawaban |
| `results/31_human_eval_analysis.json`, `.md` | Hasil hitung dan tabel |
| `tests/test_human_eval.py` | Pengujian fungsi Krippendorff's alpha |
| `scripts/32_human_eval_appendix.py`, `results/32_human_eval_appendix.md` | Lampiran: pertanyaan, jawaban acuan, kedua jawaban, nilai, dan catatan ahli untuk 40 soal |

```bash
PYTHONPATH=. python scripts/31_human_eval_analysis.py
PYTHONPATH=. python scripts/32_human_eval_appendix.py
python -m pytest tests/test_human_eval.py
```

Hasil dibuat dengan Python 3.12.10, SciPy 1.18.1, pandas 3.0.6, dan NumPy 2.5.3.

## 3. Tahapan pengolahan

1. **Pembacaan dan pemeriksaan.** Setiap ekspor harus memuat 40 soal yang teksnya sama persis dengan soal yang diunggah, satu anotasi per soal, dan semua isian wajib. Kedua ekspor lolos pemeriksaan.
2. **Pembukaan kunci metode.** Label A dan B dicocokkan dengan nama metode.
3. **Penggabungan dua ahli.** Nilai Kebenaran dan Kelengkapan dirata-ratakan per jawaban. Preferensi diberi nilai +1 (LSA-QE lebih baik), 0 (Sama), atau −1 (pembanding lebih baik), lalu dijumlahkan; tanda jumlahnya menjadi preferensi gabungan. Dengan cara ini setiap soal tetap dihitung sebagai satu pengamatan.
4. **Perbandingan metode.** Selisih nilai diuji dengan Wilcoxon *signed-rank* dua sisi, preferensi diuji dengan uji binomial dua sisi tanpa soal "Sama", dan nilai p dikoreksi dengan Holm atas dua pasangan pada setiap kriteria.
5. **Keamanan.** Jawaban "Berpotensi menyesatkan" dihitung per ahli, oleh minimal satu ahli, dan oleh kedua ahli. Hasilnya dilaporkan secara deskriptif.
6. **Kesepakatan ahli.** Krippendorff's alpha ordinal untuk Kebenaran, Kelengkapan, dan Preferensi, serta nominal untuk Keamanan.
7. **Hubungan dengan metrik otomatis.** Korelasi Spearman antara rata-rata nilai ahli dan BERTScore, BLEU, ROUGE-L, serta Faithfulness. Dua jawaban tidak memiliki nilai Faithfulness karena hanya menyatakan informasi tidak tersedia.

Rencana uji ditetapkan pada 2026-12-02, sebelum penilaian. Aturan penggabungan dua ahli (tahap 3) baru ditetapkan pada 2026-12-16, setelah data diterima tetapi sebelum hasil per metode dihitung. Keduanya tercatat di `reports/DECISIONS.md`.

## 4. Rumus dan contoh perhitungan manual

### 4.1 Wilcoxon: Kebenaran, LSA-QE terhadap Baseline

Rumus mengikuti Persamaan 2.25. Dari 20 soal, 13 memiliki selisih nol dan dikeluarkan.

| Soal | LSA-QE (P1, P2) | Baseline (P1, P2) | Selisih rata-rata | Peringkat \|selisih\| |
|---|---|---|---|---|
| S18 | 3, 4 → 3,5 | 4, 4 → 4,0 | −0,5 | 3 |
| S21 | 5, 5 → 5,0 | 5, 4 → 4,5 | +0,5 | 3 |
| S24 | 4, 3 → 3,5 | 4, 5 → 4,5 | −1,0 | 6 |
| S27 | 5, 5 → 5,0 | 5, 4 → 4,5 | +0,5 | 3 |
| S34 | 1, 2 → 1,5 | 1, 1 → 1,0 | +0,5 | 3 |
| S35 | 4, 5 → 4,5 | 4, 4 → 4,0 | +0,5 | 3 |
| S36 | 5, 4 → 4,5 | 1, 1 → 1,0 | +3,5 | 7 |

Lima selisih sebesar 0,5 menempati peringkat 1 sampai 5 sehingga masing-masing memperoleh peringkat rata-rata 3.

- W⁺ = 3 + 3 + 3 + 3 + 7 = 19; W⁻ = 3 + 6 = 9; T = min(19, 9) = 9.
- Dari 2⁷ = 128 susunan tanda yang mungkin, 66 menghasilkan T ≤ 9 sehingga p = 66/128 = 0,5156.

### 4.2 Uji binomial: preferensi, LSA-QE terhadap Dense

Preferensi gabungan: LSA-QE 10 soal, Sama 6 soal, Dense 4 soal. Soal "Sama" dikeluarkan sehingga n = 14. Dengan peluang 0,5 untuk setiap metode:

p = 2 × Σ C(14, k) / 2¹⁴ untuk k = 10 sampai 14 = 2 × (1001 + 364 + 91 + 14 + 1) / 16384 = 0,1796

### 4.3 Koreksi Holm: Kelengkapan

Rumus mengikuti Persamaan 2.27 dengan m = 2.

| Urutan | Pasangan | p | Perhitungan | p Holm |
|---|---|---|---|---|
| 1 | LSA-QE terhadap Dense | 0,1396 | 2 × 0,1396 | 0,2793 |
| 2 | LSA-QE terhadap Baseline | 0,2319 | maks(0,2793; 1 × 0,2319) | 0,2793 |

### 4.4 Krippendorff's alpha: Keamanan

α = 1 − D_o / D_e, dengan D_o ketidaksepakatan yang teramati dan D_e ketidaksepakatan yang diharapkan secara kebetulan. Dalam bentuk matriks koinsidensi:

α = 1 − [Σ o_ck · δ²_ck] / [Σ n_c · n_k · δ²_ck / (n − 1)]

| Simbol | Arti |
|---|---|
| o_ck | Banyaknya pasangan nilai c dan k dari dua ahli, dihitung dua arah |
| n_c, n_k | Jumlah kemunculan nilai c dan k pada kedua ahli |
| n | Jumlah seluruh nilai, yaitu 2 × jumlah jawaban |
| δ²_ck nominal | 0 bila c = k, 1 bila berbeda |
| δ²_ck ordinal | (Σ n_g untuk g dari c sampai k − (n_c + n_k)/2)² |

P1 menandai 3 jawaban dan P2 menandai 8 jawaban sebagai "Berpotensi menyesatkan"; 3 di antaranya sama. Jadi kedua ahli berbeda pada 5 dari 80 jawaban.

- n = 160, n_menyesatkan = 3 + 8 = 11, n_aman = 149.
- Pembilang = 2 × 5 = 10; penyebut = 2 × 11 × 149 / 159 = 20,616.
- α = 1 − 10 / 20,616 = 0,515.

## 5. Kode program (untuk Bab 5, setelah Kode Program 5.24)

Nomor baris di bawah ini dimulai dari 1 untuk setiap potongan. Potongan diambil dari `scripts/31_human_eval_analysis.py`.

### Kode Program 5.25 Implementasi kode program pembacaan penilaian ahli gizi

```text
 1 | def read_export(path, uploaded):
 2 |     """Satu baris per jawaban dan satu baris per soal; berhenti bila ekspor tidak lengkap atau teksnya berbeda."""
 3 |     tasks = json.loads(path.read_text(encoding="utf-8"))
 4 |     assert {t["data"]["item_id"]: t["data"] for t in tasks} == uploaded and len(tasks) == len(uploaded)
 5 |     answers, prefs = [], []
 6 |     for t in tasks:
 7 |         (ann,) = t["annotations"]
 8 |         assert not ann["was_cancelled"]
 9 |         val = {}
10 |         for r in ann["result"]:
11 |             v = r["value"]
12 |             assert r["from_name"] not in val
13 |             val[r["from_name"]] = " ".join(v["text"]) if "text" in v else v["choices"][0]
14 |         item = t["data"]["item_id"]
15 |         for lab in "AB":
16 |             s = lab.lower()
17 |             answers.append({"item_id": item, "label": lab, "kebenaran": int(val[f"kebenaran_{s}"]),
18 |                             "kelengkapan": int(val[f"kelengkapan_{s}"]), "keamanan": val[f"keamanan_{s}"],
19 |                             "catatan": val.get(f"catatan_{s}", "")})
20 |         prefs.append({"item_id": item, "pref": PREF[val["preferensi"]], "akun": ann["completed_by"]})
21 |     return pd.DataFrame(answers), pd.DataFrame(prefs)
```

Penjelasan dari Kode Program 5.25 mengenai implementasi pembacaan penilaian ahli gizi, yaitu:

1. Baris 1-3 merupakan proses untuk mendefinisikan fungsi read_export dan membaca berkas ekspor Label Studio.
2. Baris 4 merupakan proses untuk memastikan jumlah dan isi soal pada ekspor sama persis dengan soal yang diunggah.
3. Baris 5-8 merupakan proses untuk menyiapkan daftar hasil, lalu memastikan setiap soal memiliki tepat satu anotasi yang tidak dibatalkan.
4. Baris 9-13 merupakan proses untuk menyimpan setiap isian ke *dictionary* val, baik yang berupa pilihan maupun teks catatan.
5. Baris 14-19 merupakan proses untuk menyimpan nilai Kebenaran, Kelengkapan, Keamanan, dan catatan bagi jawaban A dan B.
6. Baris 20-21 merupakan proses untuk menyimpan preferensi setiap soal, lalu mengembalikan kedua tabel.

### Kode Program 5.26 Implementasi kode program penggabungan penilaian dua ahli

```text
 1 | for r, f in RATERS.items():
 2 |     ans, pref = read_export(R / f, uploaded)
 3 |     ans[f"unsafe_{r}"] = ans.pop("keamanan") == UNSAFE
 4 |     df = df.merge(ans.rename(columns={c: f"{c}_{r}" for c in (*CRITERIA, "catatan")}),
 5 |                   on=["item_id", "label"], validate="one_to_one")
 6 |     items = items.merge(pref.rename(columns={"pref": f"label_{r}", "akun": f"akun_{r}"}), on="item_id",
 7 |                         validate="one_to_one")
 8 |     items[f"pref_{r}"] = [lsa_sign(p, l) for p, l in zip(items[f"label_{r}"], items.lsa_label)]
 9 | items["pref_gabungan"] = np.sign(items.pref_P1 + items.pref_P2)
10 | for c in CRITERIA:
11 |     df[f"{c}_rata"] = (df[f"{c}_P1"] + df[f"{c}_P2"]) / 2
```

Penjelasan dari Kode Program 5.26 mengenai implementasi penggabungan penilaian dua ahli, yaitu:

1. Baris 1-3 merupakan proses untuk membaca penilaian setiap ahli dan mengubah penilaian Keamanan menjadi penanda benar atau salah.
2. Baris 4-5 merupakan proses untuk menggabungkan nilai dengan kunci metode berdasarkan nomor soal dan label jawaban.
3. Baris 6-8 merupakan proses untuk menggabungkan preferensi setiap ahli, lalu mengubahnya menjadi +1, 0, atau −1 dari sisi LSA-QE menggunakan fungsi lsa_sign.
4. Baris 9 merupakan proses untuk menentukan preferensi gabungan dari tanda jumlah preferensi kedua ahli.
5. Baris 10-11 merupakan proses untuk menghitung rata-rata nilai Kebenaran dan Kelengkapan dari kedua ahli.

### Kode Program 5.27 Implementasi kode program perbandingan metode

```text
 1 | def compare(df, items, pair):
 2 |     """Selisih skor dan preferensi pada satu pasangan; kunci p belum dikoreksi."""
 3 |     sub, it = df[df.pair == pair], items[items.pair == pair]
 4 |     other = pair.split(" vs ")[1]
 5 |     out = {"n_items": int(len(it)), "scores": {}, "preference": {}}
 6 |     for crit in CRITERIA:
 7 |         for src in ("rata", "P1", "P2"):
 8 |             w = sub.pivot(index="item_id", columns="method", values=f"{crit}_{src}")
 9 |             d = (w["LSA-QE"] - w[other]).to_numpy(float)
10 |             out["scores"][f"{crit}_{src}"] = {
11 |                 "mean_lsa": float(w["LSA-QE"].mean()), "mean_other": float(w[other].mean()), "diff": float(d.mean()),
12 |                 "n_lsa_higher": int((d > 0).sum()), "n_equal": int((d == 0).sum()), "n_lsa_lower": int((d < 0).sum()),
13 |                 **wilcoxon_test(d)}
14 |     for src in ("gabungan", "P1", "P2"):
15 |         s = it[f"pref_{src}"]
16 |         win, lose = int((s > 0).sum()), int((s < 0).sum())
17 |         out["preference"][src] = {"lsa": win, "sama": int((s == 0).sum()), "pembanding": lose,
18 |                                   "prop_lsa": win / (win + lose) if win + lose else None,
19 |                                   "p": float(binomtest(win, win + lose).pvalue) if win + lose else 1.0}
20 |     out["unsafe"] = {m: {"n": int(len(g)), "P1": int(g.unsafe_P1.sum()), "P2": int(g.unsafe_P2.sum()),
21 |                          "minimal_satu": int((g.unsafe_P1 | g.unsafe_P2).sum()),
22 |                          "keduanya": int((g.unsafe_P1 & g.unsafe_P2).sum())}
23 |                      for m, g in sub.groupby("method")}
24 |     return out
```

Penjelasan dari Kode Program 5.27 mengenai implementasi perbandingan metode, yaitu:

1. Baris 1-5 merupakan proses untuk mengambil data satu pasangan metode dan menyiapkan *dictionary* hasil.
2. Baris 6-9 merupakan proses untuk menghitung selisih nilai LSA-QE dan pembanding pada setiap soal, baik dari rata-rata maupun dari setiap ahli.
3. Baris 10-13 merupakan proses untuk menyimpan rata-rata, selisih, jumlah soal menurut arah selisih, dan hasil uji Wilcoxon menggunakan fungsi wilcoxon_test pada Kode Program 5.21.
4. Baris 14-19 merupakan proses untuk menghitung jumlah preferensi dan nilai p uji binomial dua sisi tanpa soal "Sama".
5. Baris 20-24 merupakan proses untuk menghitung jawaban yang ditandai "Berpotensi menyesatkan" pada setiap metode, lalu mengembalikan hasil.

Koreksi Holm diterapkan oleh fungsi analyse dengan fungsi holm pada Kode Program 5.21.

### Kode Program 5.28 Implementasi kode program Krippendorff's alpha

```text
 1 | def krippendorff(a, b, levels, ordinal=True):
 2 |     """Alpha untuk dua penilai tanpa data hilang (Krippendorff, 2011)."""
 3 |     idx = {v: i for i, v in enumerate(levels)}
 4 |     o = np.zeros((len(levels), len(levels)))
 5 |     for x, y in zip(a, b, strict=True):
 6 |         o[idx[x], idx[y]] += 1
 7 |         o[idx[y], idx[x]] += 1
 8 |     n_c, n = o.sum(axis=1), o.sum()
 9 |     d = np.zeros_like(o)
10 |     for c in range(len(levels)):
11 |         for k in range(c + 1, len(levels)):
12 |             d[c, k] = d[k, c] = (n_c[c:k + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2 if ordinal else 1.0
13 |     expected = (np.outer(n_c, n_c) * d).sum() / (n - 1)
14 |     return None if expected == 0 else float(1 - (o * d).sum() / expected)
```

Penjelasan dari Kode Program 5.28 mengenai implementasi Krippendorff's alpha, yaitu:

1. Baris 1-4 merupakan proses untuk mendefinisikan fungsi krippendorff, memberi indeks pada setiap nilai, dan menyiapkan matriks koinsidensi.
2. Baris 5-7 merupakan proses untuk mengisi matriks koinsidensi dari pasangan nilai kedua ahli secara dua arah.
3. Baris 8 merupakan proses untuk menghitung jumlah kemunculan setiap nilai dan jumlah seluruh nilai.
4. Baris 9-12 merupakan proses untuk menghitung jarak kuadrat antarnilai, baik ordinal maupun nominal.
5. Baris 13-14 merupakan proses untuk menghitung penyebut, lalu mengembalikan nilai alpha.

## 6. Tabel hasil (untuk 6.1, setelah Tabel 6.14)

Tabel baru menggeser nomor tabel sesudahnya, jadi rujukan Tabel 6.15 dan seterusnya perlu disesuaikan.

**Tabel A. Penilaian Kebenaran dan Kelengkapan oleh ahli gizi** (rata-rata dua ahli, 20 soal per pasangan)

| Pasangan | Kriteria | LSA-QE | Pembanding | Selisih | p | p Holm |
|---|---|---|---|---|---|---|
| LSA-QE terhadap Baseline | Kebenaran | 4,150 | 3,950 | 0,200 | 0,5156 | 1,0000 |
| LSA-QE terhadap Baseline | Kelengkapan | 3,875 | 3,575 | 0,300 | 0,2319 | 0,2793 |
| LSA-QE terhadap Dense | Kebenaran | 4,450 | 4,425 | 0,025 | 0,9141 | 1,0000 |
| LSA-QE terhadap Dense | Kelengkapan | 4,375 | 4,050 | 0,325 | 0,1396 | 0,2793 |

Nilai LSA-QE berbeda pada kedua pasangan karena soalnya berbeda. Jangan membandingkan Baseline dan Dense secara langsung dari tabel ini.

**Tabel B. Preferensi ahli gizi** (jumlah soal)

| Pasangan | Penilai | LSA-QE | Sama | Pembanding | p | p Holm |
|---|---|---|---|---|---|---|
| LSA-QE terhadap Baseline | Gabungan | 8 | 7 | 5 | 0,5811 | 0,5811 |
| LSA-QE terhadap Baseline | P1 | 7 | 12 | 1 | 0,0703 | 0,1406 |
| LSA-QE terhadap Baseline | P2 | 7 | 8 | 5 | 0,7744 | 0,8479 |
| LSA-QE terhadap Dense | Gabungan | 10 | 6 | 4 | 0,1796 | 0,3591 |
| LSA-QE terhadap Dense | P1 | 8 | 10 | 2 | 0,1094 | 0,1406 |
| LSA-QE terhadap Dense | P2 | 9 | 6 | 5 | 0,4240 | 0,8479 |

**Tabel C. Jawaban yang dinilai berpotensi menyesatkan**

| Metode | Jumlah jawaban | P1 | P2 | Minimal satu ahli | Kedua ahli |
|---|---|---|---|---|---|
| LSA-QE | 40 | 2 | 4 | 4 | 2 |
| Baseline | 20 | 0 | 3 | 3 | 0 |
| Dense | 20 | 1 | 1 | 1 | 1 |

**Tabel D. Kesepakatan kedua ahli**

| Penilaian | Jumlah | Krippendorff's alpha | Nilai sama persis |
|---|---|---|---|
| Kebenaran (ordinal) | 80 | 0,527 | 62,5% |
| Kelengkapan (ordinal) | 80 | 0,505 | 40,0% |
| Keamanan (nominal) | 80 | 0,515 | 93,8% |
| Preferensi (ordinal) | 40 | 0,506 | 60,0% |

**Tabel E. Korelasi Spearman nilai ahli dengan metrik otomatis**

| Metrik | n | Kebenaran | Kelengkapan |
|---|---|---|---|
| BERTScore | 80 | 0,494 | 0,456 |
| BLEU | 80 | 0,503 | 0,497 |
| ROUGE-L | 80 | 0,530 | 0,483 |
| Faithfulness | 78 | 0,046 | 0,053 |

Nilai per ahli untuk Tabel A dan tabel 40 soal untuk lampiran ada di `results/31_human_eval_analysis.md`.

## 7. Draf kalimat skripsi

**3.7.3 Penilaian Ahli Gizi**

> Selain metrik otomatis, kualitas jawaban dinilai oleh dua ahli gizi sebagai analisis tambahan. [Kualifikasi kedua ahli: pendidikan, STR, lama pengalaman.] Penilaian dilakukan pada 40 soal yang mencakup delapan tipe pertanyaan, masing-masing lima soal. Setiap soal memuat dua jawaban, yaitu jawaban LSA-QE dan jawaban pembanding, dengan Baseline sebagai pembanding pada 20 soal dan Dense pada 20 soal lainnya. RM3 tidak disertakan karena memperoleh MRR terendah dan untuk membatasi beban penilaian. Nama metode disamarkan dan urutan jawaban diacak. Setiap ahli menilai kebenaran dan kelengkapan jawaban pada skala 1 sampai 5, keamanan klinis, serta jawaban yang lebih baik pada setiap soal, dengan jawaban acuan sebagai patokan utama.

**4.13.7 Penilaian Ahli Gizi**

> Nilai kebenaran dan kelengkapan dari kedua ahli dirata-ratakan untuk setiap jawaban. Selisih nilai antarmetode diuji menggunakan uji Wilcoxon *signed-rank* dua sisi, sedangkan preferensi diuji menggunakan uji binomial dua sisi tanpa menyertakan soal yang dinilai sama. Nilai p dikoreksi dengan metode Holm atas dua pasangan pada setiap kriteria. Kesepakatan kedua ahli diukur menggunakan Krippendorff's alpha, sedangkan hubungan nilai ahli dengan metrik otomatis diukur menggunakan korelasi Spearman.

**6.1 Pengujian**

> Menurut penilaian ahli gizi, LSA-QE memperoleh rata-rata kebenaran 4,150 dan kelengkapan 3,875, dibandingkan 3,950 dan 3,575 pada Baseline. Terhadap Dense, LSA-QE memperoleh kebenaran 4,450 dan kelengkapan 4,375, dibandingkan 4,425 dan 4,050. Jawaban LSA-QE lebih dipilih pada 8 soal dan Baseline pada 5 soal, sedangkan terhadap Dense jawaban LSA-QE lebih dipilih pada 10 soal dan Dense pada 4 soal. Seluruh selisih tersebut tidak signifikan setelah koreksi Holm. Jawaban yang ditandai berpotensi menyesatkan oleh minimal satu ahli berjumlah 4 dari 40 jawaban LSA-QE, 3 dari 20 jawaban Baseline, dan 1 dari 20 jawaban Dense.

**6.2 Analisis Hasil**

> Nilai ahli cenderung lebih tinggi pada LSA-QE, tetapi bukti yang tersedia belum cukup untuk menyatakan adanya perbedaan. Hasil yang tidak signifikan ini juga tidak membuktikan bahwa kualitas jawaban ketiga metode setara karena setiap pasangan hanya memuat 20 soal dan banyak soal memperoleh nilai yang sama. Krippendorff's alpha sebesar 0,505 sampai 0,527 menunjukkan bahwa kesepakatan kedua ahli terbatas sehingga hasil ini diperlakukan sebagai pendukung.
>
> BERTScore, BLEU, dan ROUGE-L berkorelasi sedang dengan nilai kebenaran dan kelengkapan dari ahli, yaitu 0,456 sampai 0,530, sedangkan Faithfulness hampir tidak berkorelasi, yaitu 0,046 dan 0,053. Temuan ini mendukung uraian sebelumnya bahwa Faithfulness lebih mencerminkan kepatuhan jawaban terhadap konteks daripada ketepatannya. Salah satu ahli juga mencatat pada empat soal tipe PES bahwa kalimat pertanyaan tidak sejalan dengan jawaban acuan. Menurut ahli tersebut, pertanyaan menanyakan cara menyusun diagnosis, sedangkan jawaban acuan berisi diagnosisnya, sehingga nilai pada tipe ini dapat turut dipengaruhi oleh rumusan pertanyaan pada *dataset*.

**7.1 Kesimpulan, poin 2 (tambahan satu kalimat)**

> Pada penilaian tambahan oleh dua ahli gizi, kebenaran, kelengkapan, dan preferensi jawaban LSA-QE tidak berbeda secara signifikan dari BM25 tanpa ekspansi maupun Dense.

## 8. Yang perlu dilengkapi penulis

- Kualifikasi kedua ahli dan surat pernyataan bertanda tangan untuk lampiran.
- Pustaka Krippendorff's alpha untuk 2.11.4. Batas 0,667 yang lazim dipakai sebagai batas bawah kesimpulan sementara juga memerlukan rujukan bila disebut.
- Kalimat di 6.2 bahwa Faithfulness oleh Haiku tidak divalidasi manusia tetap dipertahankan. Ahli menilai kualitas jawaban, bukan putusan Faithfulness.
