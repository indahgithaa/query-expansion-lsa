"""Retrieval Dense pada DATA PENGUJIAN seed 1–10, dua skenario, dengan model terkunci (config/locked_dense.json).

Sebelum berjalan, hash kode dicocokkan dengan kunci; bila berbeda, skrip berhenti. Masukan: embedding model terpilih
tahap dev dan test dari Kaggle (results/dense_cache/{model}_dev.* dan {model}_test.*).

Keluaran: results/20_dense_test_runs.jsonl — format sama dengan results/04_test_runs.jsonl, method = "Dense".
"""
import hashlib
import json
import time

from qe_lsa import config, dense
from qe_lsa.data import load_corpus
from qe_lsa.split import load_paraphrases, question_text, split_documents

TOP = 20


def verify_lock():
    lock = json.loads((config.ROOT / "config" / "locked_dense.json").read_text(encoding="utf-8"))
    for rel, digest in lock["sha256"].items():
        if hashlib.sha256((config.ROOT / rel).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Berkas {rel} berubah sejak konfigurasi Dense dikunci. Hentikan.")
    spec = dense.CANDIDATES[lock["model_key"]]
    assert spec["revision"] == lock["revision"] and spec["name"] == lock["name"]
    return lock


def main():
    lock = verify_lock()
    key = lock["model_key"]
    t0 = time.time()
    corpus = load_corpus()
    para = load_paraphrases()
    parts = {s: split_documents(corpus, s) for s in config.SEEDS}
    test_docs = sorted({d for p in parts.values() for d in p["test"]})
    emb, qemb, metas = dense.load_embeddings(key, ("dev", "test"))
    missing = {c.cid for d in test_docs for c in corpus.chunks[d]} - set(emb)
    assert not missing, f"{len(missing)} chunk uji belum di-embed"
    print(f"{key}: {len(emb)} chunk, terpotong {sum(m['n_truncated'] for m in metas.values())}", flush=True)
    mats = {d: dense.doc_matrix(corpus, d, emb) for d in test_docs}
    out = config.RESULTS_DIR / "20_dense_test_runs.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for seed in config.SEEDS:
            units = sorted((q for q in corpus.qas if q.doc_id in parts[seed]["test"]), key=lambda q: q.qid)
            for qa in units:
                for scen in ("TPL", "PARA"):
                    question = question_text(qa, seed, "test", scen, para)
                    ranked, scores = dense.rank(*mats[qa.doc_id], qemb[question])
                    f.write(json.dumps({
                        "seed": seed, "scenario": scen, "qid": qa.qid, "qtype": qa.qtype, "doc_id": qa.doc_id,
                        "method": "Dense", "question": question, "ref_cid": qa.ref_cid,
                        "rank": ranked.index(qa.ref_cid) + 1,
                        "top": ranked[:TOP], "top_scores": [round(float(s), 6) for s in scores[:TOP]],
                    }, ensure_ascii=False) + "\n")
                    n += 1
            print(f"seed {seed}: {len(units)} QA, {time.time() - t0:.0f}s", flush=True)
    print(f"{n} baris -> {out}")


if __name__ == "__main__":
    main()
