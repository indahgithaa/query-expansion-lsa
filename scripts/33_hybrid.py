"""Analisis eksploratif fusi (hybrid), keputusan 2026-12-24 di reports/DECISIONS.md.

Pemakaian: python scripts/33_hybrid.py check|dev|test
- check: embedding asli Kaggle (results/dense_cache/e5-base_{dev,test}.*, hash diverifikasi oleh
         qe_lsa.dense.load_embeddings + sha256 vektor) dicocokkan dengan peringkat Dense yang tersimpan
         (dev: results/18_dense_dev_units.csv, uji: results/20_dense_test_runs.jsonl). Syarat: peringkat acuan sama
         pada >= 99% unit dan selisih skor 20 teratas < 1e-3.
- dev  : grid 14 konfigurasi fusi x 3 metode pada data validasi seed 1–3; pilih, lalu kunci di
         config/locked_hybrid.json. Data uji tidak disentuh.
- test : satu kali pada data uji seed 1–10 dengan konfigurasi terkunci; uji 5 pasangan (Holm) pada C1 dan seluruh data.

Komponen terkunci (tidak disetel ulang): LSA-QE k=300, n=10, gamma=2,0; Dense e5-base.
Keluaran: results/33_hybrid_check.json, results/33_hybrid_dev_units.csv, results/33_hybrid_dev_selection.json,
          config/locked_hybrid.json, results/33_hybrid_test_runs.jsonl, results/33_hybrid_test.json
"""
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter

import numpy as np
import pandas as pd

from qe_lsa import config, dense
from qe_lsa.bm25 import baseline_weights
from qe_lsa.data import load_corpus
from qe_lsa.evaluate import unit_metrics
from qe_lsa.lsa import build_vocabulary, lsaqe_weights
from qe_lsa.pipeline import prepare_seed
from qe_lsa.split import load_paraphrases, question_text, split_documents
from qe_lsa.text import remove_stopwords, tokenize

R = config.RESULTS_DIR
EMB = [dense.CACHE_DIR / f"e5-base_{p}.npz" for p in ("dev", "test")]
LOCK = config.ROOT / "config" / "locked_hybrid.json"
ALPHAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RRF_K = (1, 10, 30, 60, 100)
GRID = [("cc", a) for a in ALPHAS] + [("rrf", k) for k in RRF_K]  # urutan = tie-break
HYBRIDS = {"LSA-QE+Dense": ("LSA-QE", "Dense"), "BM25+Dense": ("Baseline", "Dense"), "LSA-QE+LSI": ("LSA-QE", "LSI")}
BASES = ("Baseline", "LSA-QE", "Dense", "LSI")
PAIRS = (("LSA-QE+Dense", "Dense"), ("LSA-QE+Dense", "LSA-QE"), ("LSA-QE+Dense", "BM25+Dense"),
         ("LSA-QE+LSI", "Dense"), ("LSA-QE+LSI", "LSA-QE"))
HASHED = ["qe_lsa/bm25.py", "qe_lsa/config.py", "qe_lsa/data.py", "qe_lsa/evaluate.py", "qe_lsa/lsa.py",
          "qe_lsa/pipeline.py", "qe_lsa/split.py", "qe_lsa/text.py", "config/paraphrases.json",
          "qe_lsa/dense.py", "scripts/33_hybrid.py"]


def sha_lf(path) -> str:
    """Hash isi dengan akhir baris LF (checkout Windows mengubah LF menjadi CRLF)."""
    return hashlib.sha256((config.ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def emb_sha() -> list[str]:
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in EMB]


def load_emb():
    """Embedding asli Kaggle tahap dev + test; hash vektor harus sama dengan metadata Kaggle."""
    lock = json.loads((config.ROOT / "config" / "locked_dense.json").read_text(encoding="utf-8"))
    emb, qemb, metas = dense.load_embeddings(lock["model_key"], ("dev", "test"))
    for phase, meta in metas.items():
        z = np.load(dense.CACHE_DIR / f"{lock['model_key']}_{phase}.npz", allow_pickle=False)
        assert hashlib.sha256(z["passage_vecs"].tobytes()).hexdigest() == meta["sha256_passage_vecs"]
        assert hashlib.sha256(z["query_vecs"].tobytes()).hexdigest() == meta["sha256_query_vecs"]
    dev = json.loads((R / "18_dense_dev_selection.json").read_text(encoding="utf-8"))
    assert metas["dev"]["sha256_passage_vecs"] == dev["candidates"]["e5-base"]["sha256_passage_vecs"]
    return emb, qemb


def order_of(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def positions(scores: np.ndarray) -> np.ndarray:
    """Peringkat (mulai 1) setiap chunk menurut urutan stabil."""
    pos = np.empty(len(scores), dtype=np.int64)
    pos[order_of(scores)] = np.arange(1, len(scores) + 1)
    return pos


def minmax(s: np.ndarray) -> np.ndarray:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def fuse(a: np.ndarray, b: np.ndarray, kind: str, p) -> np.ndarray:
    if kind == "cc":
        return p * minmax(a) + (1 - p) * minmax(b)
    return 1.0 / (p + positions(a)) + 1.0 / (p + positions(b))


class SeedScorer:
    """Skor setiap komponen untuk semua chunk laporan target, urut ID chunk."""

    def __init__(self, corpus, seed, part, emb, qemb):
        self.corpus, self.emb, self.qemb = corpus, emb, qemb
        self.ctx = prepare_seed(corpus, seed, index_parts=(part,))
        lsa = self.ctx.lsa
        docs = [remove_stopwords(c.tokens) for d in self.ctx.parts["collection"] for c in corpus.chunks[d]]
        vocab, df, _ = build_vocabulary(docs)
        assert vocab == lsa.vocab
        n = len(docs)
        idf = {t: math.log(n / df[t]) for t in vocab}
        self.chunk_vec = {}
        for d in self.ctx.parts[part]:
            for c in corpus.chunks[d]:
                v = np.zeros(lsa.vectors.shape[1])
                for t, f in Counter(self.ctx.nosw[c.cid]).items():
                    j = lsa.term_index.get(t)
                    if j is not None:
                        v += (1.0 + math.log(f)) * idf[t] * lsa.vectors[j]
                nv = np.linalg.norm(v)
                self.chunk_vec[c.cid] = v / nv if nv > 0 else v

    def scores(self, doc_id: str, question: str) -> tuple[list[str], dict[str, np.ndarray]]:
        index, lsa = self.ctx.indexes[doc_id], self.ctx.lsa
        q = remove_stopwords(tokenize(question))
        cids = index.chunk_ids
        assert cids == [c.cid for c in self.corpus.chunks[doc_id]]
        out = {"Baseline": index.score(baseline_weights(q)), "LSA-QE": index.score(lsaqe_weights(lsa, q)[0]),
               "Dense": np.stack([self.emb[c] for c in cids]).astype(np.float32)
               @ np.asarray(self.qemb[question], dtype=np.float32)}
        qt = [t for t in q if t in lsa.term_index]
        cen = lsa.vectors[[lsa.term_index[t] for t in qt]].mean(axis=0) if qt else np.zeros(lsa.vectors.shape[1])
        nc = np.linalg.norm(cen)
        out["LSI"] = (np.stack([self.chunk_vec[c] for c in cids]) @ (cen / nc)) if nc > 0 else np.zeros(len(cids))
        return cids, out


def units(corpus, para, seeds, part, emb, qemb):
    """Iterasi (baris unit, cids, skor komponen) untuk semua unit pada bagian data."""
    for seed in seeds:
        sc = SeedScorer(corpus, seed, part, emb, qemb)
        for qa in sorted((q for q in corpus.qas if q.doc_id in sc.ctx.parts[part]), key=lambda q: q.qid):
            for scen in ("TPL", "PARA"):
                text = question_text(qa, seed, part, scen, para)
                cids, s = sc.scores(qa.doc_id, text)
                yield dict(seed=seed, scenario=scen, qid=qa.qid, qtype=qa.qtype, doc_id=qa.doc_id,
                           ref=cids.index(qa.ref_cid), question=text), cids, s
        print(f"  {part} seed {seed} selesai", flush=True)


def check():
    corpus, para = load_corpus(), load_paraphrases()
    emb, qemb = load_emb()
    dev = pd.read_csv(R / "18_dense_dev_units.csv").query("model == 'e5-base'").set_index(["seed", "scenario", "qid"])
    test = pd.read_json(R / "20_dense_test_runs.jsonl", lines=True).set_index(["seed", "scenario", "qid"])
    out = {}
    for part, seeds, ref in (("dev", config.TUNING_SEEDS, dev), ("test", config.SEEDS, test)):
        same, n, maxdiff = 0, 0, 0.0
        for u, cids, s in units(corpus, para, seeds, part, emb, qemb):
            pos = positions(s["Dense"])
            k = (u["seed"], u["scenario"], u["qid"])
            same += int(pos[u["ref"]] == ref.loc[k, "rank"])
            n += 1
            if part == "test":
                top = ref.loc[k, "top_scores"]
                maxdiff = max(maxdiff, float(np.abs(np.sort(s["Dense"])[::-1][:len(top)] - np.array(top)).max()))
        out[part] = {"n": n, "same_rank": same, "share": same / n, "max_top20_score_diff": maxdiff}
    out["pass"] = all(v["share"] >= 0.99 for v in (out["dev"], out["test"])) and out["test"]["max_top20_score_diff"] < 1e-3
    (R / "33_hybrid_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def run_rows(corpus, para, seeds, part, emb, qemb, configs):
    """configs: {metode: [(kind, p), ...]}; kembalikan baris peringkat acuan per metode/konfigurasi."""
    rows, tops = [], []
    for u, cids, s in units(corpus, para, seeds, part, emb, qemb):
        base = {k: u[k] for k in ("seed", "scenario", "qid", "qtype", "doc_id")}
        ranked = {m: s[m] for m in BASES}
        for m in BASES:
            rows.append(base | {"method": m, "config": "-", "rank": int(positions(s[m])[u["ref"]])})
        for h, (a, b) in HYBRIDS.items():
            for kind, p in configs[h]:
                f = fuse(s[a], s[b], kind, p)
                rows.append(base | {"method": h, "config": f"{kind}={p}", "rank": int(positions(f)[u["ref"]])})
                ranked[h] = f
        if part == "test":
            for m, f in ranked.items():
                o = order_of(f)
                tops.append(base | {"method": m, "question": u["question"], "rank": int(positions(f)[u["ref"]]),
                                    "top": [cids[i] for i in o[:20]]})
    df = pd.DataFrame(rows)
    df["rr"] = 1.0 / df["rank"]
    return df, tops


def summarize(df):
    g = df.groupby(["method", "config", "scenario"])["rr"].mean().unstack("scenario")
    g["criterion"] = (g["TPL"] + g["PARA"]) / 2
    return g.reset_index()


def select(summary, method):
    order = {f"{k}={p}": i for i, (k, p) in enumerate(GRID)}
    s = summary[summary.method == method].assign(o=lambda x: x.config.map(order))
    return s.sort_values(["criterion", "o"], ascending=[False, True]).iloc[0]


def dev():
    chk = json.loads((R / "33_hybrid_check.json").read_text(encoding="utf-8"))
    assert chk["pass"], "embedding tidak lolos pemeriksaan"
    corpus, para = load_corpus(), load_paraphrases()
    emb, qemb = load_emb()
    df, _ = run_rows(corpus, para, config.TUNING_SEEDS, "dev", emb, qemb, {h: GRID for h in HYBRIDS})
    df.to_csv(R / "33_hybrid_dev_units.csv", index=False)
    # konsistensi dengan hasil validasi sebelumnya
    ref = json.loads((R / "02_dev_selection.json").read_text(encoding="utf-8"))
    dsel = json.loads((R / "18_dense_dev_selection.json").read_text(encoding="utf-8"))
    summ = summarize(df)
    crit = summ.set_index(["method", "config"])["criterion"]
    consistency = {"Baseline": [crit[("Baseline", "-")], ref["baseline"]["criterion"]],
                   "LSA-QE": [crit[("LSA-QE", "-")], ref["selected"]["LSA-QE"]["criterion"]],
                   "Dense": [crit[("Dense", "-")], dsel["candidates"]["e5-base"]["criterion"]]}
    sel, loso = {}, {}
    for h in HYBRIDS:
        best = select(summ, h)
        sel[h] = {"config": best["config"], "TPL": best["TPL"], "PARA": best["PARA"], "criterion": best["criterion"]}
        loso[h] = []
        for held in config.TUNING_SEEDS:
            pick = select(summarize(df[df.seed != held]), h)["config"]
            te = summarize(df[df.seed == held]).set_index(["method", "config"])["criterion"]
            loso[h].append({"held_out_seed": held, "selected_on_other_two": pick,
                            "heldout_selected": te[(h, pick)], "heldout_full_selection": te[(h, best["config"])],
                            "heldout_best": te[h].max()})
    out = {"n_units": int((df.method == "Baseline").sum()), "criterion": "mean(MRR_TPL, MRR_PARA), dev seed 1-3",
           "consistency_with_previous": consistency, "components": {m: crit[(m, "-")] for m in BASES},
           "grid": summ[summ.method.isin(list(HYBRIDS))].to_dict("records"), "selected": sel,
           "leave_one_seed_out": loso}
    (R / "33_hybrid_dev_selection.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    lock = {"locked_at": "2026-12-24", "source": "results/33_hybrid_dev_selection.json",
            "selected": {h: v["config"] for h, v in sel.items()}, "pairs": [list(p) for p in PAIRS],
            "embedding_sha256": emb_sha(),
            "sha256_lf": {p: sha_lf(p) for p in HASHED}}
    LOCK.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("consistency_with_previous", "components", "selected",
                                          "leave_one_seed_out")}, indent=1, default=float))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for p, d in lock["sha256_lf"].items():
        if sha_lf(p) != d:
            raise SystemExit(f"Berkas {p} berubah sejak konfigurasi hybrid dikunci. Hentikan.")
    assert emb_sha() == lock["embedding_sha256"]
    configs = {}
    for h, c in lock["selected"].items():
        kind, p = c.split("=")
        configs[h] = [(kind, float(p) if kind == "cc" else int(p))]
    corpus, para = load_corpus(), load_paraphrases()
    emb, qemb = load_emb()
    df, tops = run_rows(corpus, para, config.SEEDS, "test", emb, qemb, configs)
    with (R / "33_hybrid_test_runs.jsonl").open("w", encoding="utf-8") as f:
        for t in tops:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    # pemeriksaan: komponen sama dengan hasil uji yang sudah ada
    old = pd.concat([pd.read_json(R / n, lines=True) for n in ("04_test_runs.jsonl", "20_dense_test_runs.jsonl")])
    old = old.set_index(["seed", "scenario", "qid", "method"])["rank"]
    cur = df[df.method.isin(["Baseline", "LSA-QE", "Dense"])].set_index(["seed", "scenario", "qid", "method"])["rank"]
    match = {m: float((cur.xs(m, level=3) == old.xs(m, level=3).loc[cur.xs(m, level=3).index]).mean())
             for m in ("Baseline", "LSA-QE", "Dense")}

    methods = ("Baseline", "LSA-QE", "Dense", "LSI", *HYBRIDS)
    wide = df.pivot_table(index=["seed", "scenario", "qid", "qtype", "doc_id"], columns="method",
                          values="rank").reset_index().sort_values(["seed", "scenario", "qid"]).reset_index(drop=True)
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    retr = _script("07_eval_retrieval")
    out = {"selected": lock["selected"], "component_rank_match_with_previous_runs": match,
           "pairs": [f"{a} vs {b}" for a, b in PAIRS]}
    for name, sub in (("clean_C1", wide[~wide.doc_id.isin(dev_docs)]), ("all_units", wide)):
        sub = sub.reset_index(drop=True)
        rep = retr.report(sub, methods, PAIRS)
        strata = (sub["seed"].astype(str) + "|" + sub["scenario"]).to_numpy()
        r5 = {m: (sub[m].to_numpy() <= 5).astype(float) for m in methods}
        rep["significance_secondary"]["r@5"] = retr.paired_tests(r5, strata, PAIRS, "delta")
        out[name] = rep
    (R / "33_hybrid_test.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    print("cocok dengan run lama:", match)
    for name in ("clean_C1", "all_units"):
        u = out[name]
        print(f"== {name}: {u['n_units']} unit")
        for m in methods:
            o = u["overall"][m]
            print(f"   {m:13s} MRR {o['mrr']:.4f} R@5 {o['r@5']:.4f} R@10 {o['r@10']:.4f} nDCG@10 {o['ndcg10']:.4f}"
                  f" | TPL {u['robustness'][m]['mrr_tpl']:.4f} PARA {u['robustness'][m]['mrr_para']:.4f}")
        for t in u["significance"]:
            print(f"   [MRR] {t['pair']}: {t['delta_mrr']:+.4f} CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                  f"p_Holm {t['p_holm']:.3g} -> {t['significant']}")
        for k, ts in u["significance_secondary"].items():
            for t in ts:
                print(f"   [{k}] {t['pair']}: {t['delta']:+.4f} CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                      f"p_Holm {t['p_holm']:.3g} -> {t['significant']}")


if __name__ == "__main__":
    {"check": check, "dev": dev, "test": test}[sys.argv[1]]()
