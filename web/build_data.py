"""Data untuk demo web (web/site/data/). Indeks dibangun dari SELURUH 120 laporan (bukan pembagian seed evaluasi).

Metode demo: LSA-QE (k=300, n=10, gamma=2; config/locked_config.json), BM25 (Baseline), Dense (e5-base), dan
BM25+Dense (config/locked_hybrid.json). LSI+Dense dinonaktifkan untuk saat ini.

- meta.json: laporan, pertanyaan template per tipe, stopword, kosakata LSA, konfigurasi terkunci
- chunks.json: satu larik [cid, teks] per baris, urut laporan lalu cid
- lsa_terms.bin (vektor term LSA k=300), dense.bin (embedding chunk): float16
  (format: uint32 baris, uint32 dimensi, float16[baris*dimensi])
- ref_ranks.json (ke <outdir_ref>): peringkat presisi penuh dari kode Python, untuk uji paritas JS

  PYTHONPATH=. python web/build_data.py <outdir_ref> <npz tambahan>...
  (npz tambahan: embedding chunk yang tidak ada di output Kaggle; kunci passage_cids/passage_vecs atau cids/vecs)
"""
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from qe_lsa import config, dense
from qe_lsa.bm25 import BM25Index, baseline_weights
from qe_lsa.data import QTYPES, load_corpus
from qe_lsa.lsa import build_lsa, lsaqe_weights
from qe_lsa.split import load_paraphrases, question_text
from qe_lsa.text import remove_stopwords, stopwords, tokenize

OUT = config.ROOT / "web" / "site" / "data"


def write_f16(path: Path, mat: np.ndarray):
    mat = np.asarray(mat, dtype=np.float32)
    with path.open("wb") as f:
        f.write(struct.pack("<II", *mat.shape))
        f.write(mat.astype("<f2").tobytes())


def minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def positions(s):
    pos = np.empty(len(s), dtype=np.int64)
    pos[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
    return pos


def fuse(a, b, cfg):
    kind, p = cfg.split("=")
    if kind == "cc":
        return float(p) * minmax(a) + (1 - float(p)) * minmax(b)
    return 1.0 / (int(p) + positions(a)) + 1.0 / (int(p) + positions(b))


def main(ref_dir, *extra):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((config.ROOT / "config" / "locked_config.json").read_text(encoding="utf-8"))["LSA-QE"]
    hyb = json.loads((config.ROOT / "config" / "locked_hybrid.json").read_text(encoding="utf-8"))["selected"]
    k, n_terms, gamma = lock["k"], lock["n_terms"], lock["gamma"]
    corpus = load_corpus()
    chunks = [c for d in corpus.doc_ids for c in corpus.chunks[d]]
    emb, qemb, _ = dense.load_embeddings("e5-base", ("dev", "test"))
    for path in extra:
        z = np.load(path, allow_pickle=False)
        cids, vecs = (z["passage_cids"], z["passage_vecs"]) if "passage_cids" in z else (z["cids"], z["vecs"])
        for cid, v in zip(cids.tolist(), vecs):
            assert cid not in emb
            emb[cid] = v
    assert all(c.cid in emb for c in chunks), "masih ada chunk tanpa embedding"

    docs = [remove_stopwords(c.tokens) for c in chunks]
    model = build_lsa(docs, k=k)
    dense_m = np.stack([emb[c.cid] for c in chunks]).astype(np.float32)
    write_f16(OUT / "lsa_terms.bin", model.vectors)
    write_f16(OUT / "dense.bin", dense_m)

    names = {d: f.removesuffix(".chunks.json").strip() for f, d in corpus.file_to_doc.items()}
    qa_docs = Counter(q.doc_id for q in corpus.qas)
    templates = {}
    for q in corpus.qas:
        templates.setdefault(q.qtype, q.question)
    meta = {
        "built_from": "seluruh 120 laporan",
        "lsaqe": {"k": k, "n_terms": n_terms, "gamma": gamma},
        "fusion": {"BM25+Dense": hyb["BM25+Dense"]},
        "bm25": {"k1": config.BM25_K1, "b": config.BM25_B, "epsilon": config.BM25_EPSILON},
        "reports": [{"id": d, "name": names[d], "n_chunks": len(corpus.chunks[d]), "n_qa": qa_docs.get(d, 0)}
                    for d in corpus.doc_ids],
        "templates": [{"qtype": t, "question": templates[t]} for t in QTYPES],
        "stopwords": sorted(stopwords()), "lsa_vocab": model.vocab,
        "dense_model": "intfloat/multilingual-e5-base@d128750597153bb5987e10b1c3493a34e5a4502a",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    with (OUT / "chunks.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps([c.cid, c.text], ensure_ascii=False) for c in chunks) + "\n]\n")

    # peringkat acuan presisi penuh (query embedding tersimpan), untuk uji paritas implementasi JS
    para = load_paraphrases()
    pos = {c.cid: i for i, c in enumerate(chunks)}
    idx, ref = {}, []
    for qa in sorted(corpus.qas, key=lambda q: q.qid):
        d = qa.doc_id
        cs = corpus.chunks[d]
        cids = [c.cid for c in cs]
        if d not in idx:
            idx[d] = BM25Index(cids, [c.tokens for c in cs])
        rows = [pos[c] for c in cids]
        for scen in ("TPL", "PARA"):
            text = question_text(qa, 1, "test", scen, para)
            q = remove_stopwords(tokenize(text))
            w, sel = lsaqe_weights(model, q, n_terms, gamma)
            s = {"BM25": idx[d].score(baseline_weights(q)), "LSA-QE": idx[d].score(w),
                 "Dense": dense_m[rows] @ np.asarray(qemb[text], dtype=np.float32)}
            s["BM25+Dense"] = fuse(s["BM25"], s["Dense"], hyb["BM25+Dense"])
            ref.append({"doc": d, "text": text, "ref_cid": qa.ref_cid, "expansion": [t for t, _ in sel],
                        **{m: [cids[i] for i in np.argsort(-v, kind="stable")[:10]] for m, v in s.items()},
                        "rank": {m: int(positions(v)[cids.index(qa.ref_cid)]) for m, v in s.items()}})
    Path(ref_dir).mkdir(parents=True, exist_ok=True)
    (Path(ref_dir) / "ref_ranks.json").write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    mrr = {m: round(float(np.mean([1 / r["rank"][m] for r in ref])), 4) for m in ref[0]["rank"]}
    print(len(chunks), "chunk;", len(model.vocab), "term; unit acuan", len(ref), "; MRR (indeks penuh)", mrr)
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
