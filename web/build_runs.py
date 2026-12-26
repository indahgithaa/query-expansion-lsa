"""Keluaran asli uji LSA-QE untuk demo web (web/site/data/runs.json).

Untuk setiap baris LSA-QE di results/04_test_runs.jsonl (seed 1–10, TPL/PARA), LSA pengulangan itu dibangun ulang
(qe_lsa.pipeline.prepare_seed) untuk mengambil kata tambahan (kosinus, bobot), lalu lima chunk teratas dihitung ulang
dan dicocokkan dengan yang tersimpan. Jawaban Qwen diambil dari results/generation/answers.jsonl lewat
results/05_prompt_map.csv; jawaban acuan dari dataset.

  PYTHONPATH=. python web/build_runs.py
"""
import csv
import json
from collections import defaultdict

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.lsa import lsaqe_weights
from qe_lsa.pipeline import prepare_seed
from qe_lsa.text import remove_stopwords, tokenize

R = config.ROOT / "results"
OUT = config.ROOT / "web" / "site" / "data" / "runs.json"


def main():
    lock = json.loads((config.ROOT / "config" / "locked_config.json").read_text(encoding="utf-8"))["LSA-QE"]
    runs = [r for r in map(json.loads, (R / "04_test_runs.jsonl").open(encoding="utf-8")) if r["method"] == "LSA-QE"]
    pid = {(int(p["seed"]), p["scenario"], int(p["qid"])): p["pid"]
           for p in csv.DictReader((R / "05_prompt_map.csv").open(encoding="utf-8")) if p["method"] == "LSA-QE"}
    ans = {a["pid"]: a["answer"] for a in map(json.loads, (R / "generation" / "answers.jsonl").open(encoding="utf-8"))}
    corpus = load_corpus()
    gold = {q.qid: q.answer for q in corpus.qas}
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[r["seed"]].append(r)
    out, bad, no_ans = defaultdict(list), 0, 0
    for seed in sorted(by_seed):
        ctx = prepare_seed(corpus, seed, k=lock["k"], index_parts=("test",))
        for r in by_seed[seed]:
            q = remove_stopwords(tokenize(r["question"]))
            w, sel = lsaqe_weights(ctx.lsa, q, lock["n_terms"], lock["gamma"])
            cids, scores = ctx.indexes[r["doc_id"]].rank(w)
            top = [[c, round(s, 4)] for c, s in zip(r["top"][:5], r["top_scores"][:5])]
            if cids[:5] != r["top"][:5] or any(abs(s - t) > 1e-4 for s, t in zip(scores[:5], r["top_scores"])):
                bad += 1
            total, scale = sum(c for _, c in sel), lock["gamma"] * len(q)
            a = ans.get(pid.get((seed, r["scenario"], r["qid"])))
            no_ans += a is None
            out[r["doc_id"]].append({
                "seed": seed, "scen": r["scenario"], "qid": r["qid"], "qtype": r["qtype"], "q": r["question"],
                "tokens": q, "exp": [[t, round(c, 4), round(scale * c / total, 4)] for t, c in sel],
                "top": top, "ref": r["ref_cid"], "rank": r["rank"], "answer": a, "gold": gold[r["qid"]]})
        print(f"seed {seed}: {len(by_seed[seed])} unit", flush=True)
    for d in out:
        out[d].sort(key=lambda x: (x["seed"], x["qid"], x["scen"] != "TPL"))
    OUT.write_text(json.dumps(dict(sorted(out.items())), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(runs)} unit, {len(out)} laporan; top-5 berbeda dari arsip: {bad}; tanpa jawaban: {no_ans}; "
          f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
