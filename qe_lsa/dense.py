"""Pembanding dense retrieval berbasis embedding (keputusan 2026-12-02 di reports/DECISIONS.md). Tidak memakai LLM.

Encoder multibahasa (bukan model generatif) mengubah pertanyaan dan chunk menjadi vektor ternormalisasi; skor =
kosinus (hasil kali titik). Kandidat chunk = semua chunk laporan target, sama dengan BM25. Urutan stabil atas chunk
yang terurut ID sehingga skor sama diurutkan menurut ID.

Embedding dihitung di Kaggle (kaggle/dense/, dibuat oleh scripts/17_dense_kaggle_inputs.py) dalam dua tahap:
"dev" (ketiga kandidat, laporan validasi seed 1–3) dan "test" (model terkunci, laporan uji yang belum ada).
Hasilnya disimpan di results/dense_cache/{model}_{tahap}.npz (bisa dihitung ulang; tidak masuk git).
"""
import json

import numpy as np

from . import config

CANDIDATES = {  # urutan = tie-break pemilihan
    "e5-base": {"name": "intfloat/multilingual-e5-base", "revision": "d128750597153bb5987e10b1c3493a34e5a4502a",
                "query_prefix": "query: ", "passage_prefix": "passage: "},
    "e5-large": {"name": "intfloat/multilingual-e5-large", "revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
                 "query_prefix": "query: ", "passage_prefix": "passage: "},
    "bge-m3": {"name": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181",
               "query_prefix": "", "passage_prefix": ""},
}
BATCH_SIZE = 16
CACHE_DIR = config.RESULTS_DIR / "dense_cache"


def load_embeddings(key: str, phases: tuple[str, ...]) -> tuple[dict, dict, dict]:
    """Gabungan embedding chunk (cid -> vektor), pertanyaan (teks -> vektor), dan metadata per tahap."""
    spec = CANDIDATES[key]
    chunks, queries, metas = {}, {}, {}
    for phase in phases:
        meta = json.loads((CACHE_DIR / f"{key}_{phase}.json").read_text(encoding="utf-8"))
        assert meta["name"] == spec["name"] and meta["revision"] == spec["revision"], "embedding dari model lain"
        assert meta["query_prefix"] == spec["query_prefix"] and meta["passage_prefix"] == spec["passage_prefix"]
        z = np.load(CACHE_DIR / f"{key}_{phase}.npz")
        for cid, v in zip(z["passage_cids"].tolist(), z["passage_vecs"]):
            assert cid not in chunks
            chunks[cid] = v
        for q, v in zip(z["query_texts"].tolist(), z["query_vecs"]):
            queries.setdefault(q, v)
        metas[phase] = meta
    return chunks, queries, metas


def doc_matrix(corpus, doc_id: str, emb: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    cids = [c.cid for c in corpus.chunks[doc_id]]  # sudah terurut ID (data.load_corpus)
    return cids, np.stack([emb[c] for c in cids]).astype(np.float32)


def rank(cids: list[str], mat: np.ndarray, qvec: np.ndarray) -> tuple[list[str], np.ndarray]:
    scores = mat @ np.asarray(qvec, dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    return [cids[i] for i in order], scores[order]
