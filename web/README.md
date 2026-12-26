# Demo web: LSA-QE Tanya-jawab asuhan gizi

Halaman statis di `site/`, di-deploy ke GitHub Pages (branch `gh-pages`) dan sebagai artifact claude.ai.

- **Pertanyaan dataset** pada pengulangan terpilih menampilkan keluaran asli uji (`site/data/runs.json`): token,
  kata tambahan LSA dari LSA pengulangan itu (kosinus, bobot), lima chunk BM25 berbobot, jawaban Qwen3.8-27B-INT4,
  dan jawaban acuan.
- **Pertanyaan lain** dijalankan langsung di browser: LSA-QE (k = 300, n = 10, γ = 2) dengan LSA dari seluruh
  120 laporan. Di claude.ai jawabannya disusun Claude (kapabilitas `sample`) dengan instruksi prompt yang sama seperti
  `qe_lsa/generation.py`; di GitHub Pages hanya proses retrieval yang tampil.
- Cuplikan chunk yang memuat penanda de-identifikasi (`<NAMA>`, `<TGL>`, ...) tidak ditampilkan.

## Membangun data (`site/data`)

1. `PYTHONPATH=. python web/build_data.py <outdir_ref> <e5-base_cpu.npz> <missing_emb.npz>`
   menghasilkan `meta.json`, `chunks.json`, `lsa_terms.bin`, `dense.bin`, dan `ref_ranks.json` untuk uji paritas.
   Biner disimpan sebagai teks base64 `*.f16.b64.txt`, karena berkas `.bin` disajikan sebagai unduhan oleh claude.ai.
2. `PYTHONPATH=. python web/build_runs.py` menghasilkan `runs.json` dari `results/04_test_runs.jsonl`. LSA tiap
   pengulangan dibangun ulang dan lima chunk teratas dicocokkan dengan arsip (3.444 unit, 0 berbeda).

Uji lokal: `python -m http.server 8765` di `web/site/`, buka http://127.0.0.1:8765.

## Versi lama (`site/index_v1.html`, tidak di-commit)

Membandingkan LSA-QE, BM25+Dense, Dense, dan BM25, dengan model e5-base di browser. Versi ini perlu `site/model`,
`site/lib`, dan `data/dense.f16.b64.txt` (sekitar 190 MB, tidak di-commit):

1. Model query: `python web/build_model.py <texts.json> <qemb.npz> <missing.json> <outdir>`
   (Python dengan torch, transformers, onnxruntime, onnx, onnx_ir; model dari cache HF lokal). Juga menghitung
   embedding 250 chunk (D001, D093) yang tidak ada di output Kaggle.
2. `lib/`: onnxruntime-web 1.31.1 (`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm`)
   dan @huggingface/tokenizers 0.2.0 (`tokenizers.min.mjs`).

Paritas dengan kode Python (2026-12-26), 1.716 unit, indeks penuh, MRR JS vs Python: LSA-QE 0,3295 vs 0,3295 (lima
besar sama di 1.716/1.716 unit); BM25 0,2881 (identik); BM25+Dense 0,3579 vs 0,3587; Dense 0,3171 vs 0,3177.
Tokenizer JS identik dengan Python pada 506/506 teks; embedding query model browser berkosinus min 0,99963.
