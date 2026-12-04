"""Pemilihan model Dense pada DATA VALIDASI seed 1–3 (keputusan 2026-12-02 di reports/DECISIONS.md).

Kriteria sama dengan scripts/02_dev_grid.py: rata-rata MRR(TPL) dan MRR(PARA) atas seluruh unit validasi seed 1–3.
Tie-break: urutan kandidat di qe_lsa.dense.CANDIDATES. Kestabilan: leave-one-seed-out.
Masukan: embedding tahap dev dari Kaggle (results/dense_cache/*_dev.*); data pengujian tidak disentuh.

Keluaran: results/18_dense_dev_units.csv, results/18_dense_dev_selection.json
"""
import json
from importlib.metadata import version

import pandas as pd

from qe_lsa import config, dense
from qe_lsa.data import load_corpus
from qe_lsa.split import load_paraphrases, question_text, split_documents


def main():
    corpus = load_corpus()
    para = load_paraphrases()
    parts = {s: split_documents(corpus, s) for s in config.TUNING_SEEDS}
    dev_docs = sorted({d for p in parts.values() for d in p["dev"]})
    rows, stats = [], {}
    for key, spec in dense.CANDIDATES.items():
        emb, qemb, metas = dense.load_embeddings(key, ("dev",))
        meta = metas["dev"]
        assert set(emb) == {c.cid for d in dev_docs for c in corpus.chunks[d]}, "embedding memuat chunk non-validasi"
        mats = {d: dense.doc_matrix(corpus, d, emb) for d in dev_docs}
        used = set()
        for seed in config.TUNING_SEEDS:
            units = sorted((q for q in corpus.qas if q.doc_id in parts[seed]["dev"]), key=lambda q: q.qid)
            for qa in units:
                for scen in ("TPL", "PARA"):
                    text = question_text(qa, seed, "dev", scen, para)
                    used.add(text)
                    ranked, _ = dense.rank(*mats[qa.doc_id], qemb[text])
                    rows.append(dict(seed=seed, scenario=scen, qid=qa.qid, qtype=qa.qtype, model=key,
                                     rank=ranked.index(qa.ref_cid) + 1))
        stats[key] = {k: meta[k] for k in ("name", "revision", "dim", "max_seq_length", "n_passages", "n_truncated",
                                           "max_tokens", "seconds", "sha256_passage_vecs", "environment")}
        stats[key]["n_queries_used"] = len(used)
        print(f"{key}: {meta['n_passages']} chunk, terpotong {meta['n_truncated']}", flush=True)

    units = pd.DataFrame(rows)
    units["rr"] = 1.0 / units["rank"]
    units.to_csv(config.RESULTS_DIR / "18_dense_dev_units.csv", index=False)
    order = {k: i for i, k in enumerate(dense.CANDIDATES)}

    def summarize(df):
        g = df.groupby(["model", "scenario"])["rr"].mean().unstack("scenario")
        g["criterion"] = (g["TPL"] + g["PARA"]) / 2
        return g.reset_index()

    def select(summary):
        s = summary.assign(order=summary.model.map(order))
        return s.sort_values(["criterion", "order"], ascending=[False, True]).iloc[0]

    summary = summarize(units)
    best = select(summary)
    loso = []
    for held in config.TUNING_SEEDS:
        pick = select(summarize(units[units.seed != held]))["model"]
        te = summarize(units[units.seed == held]).set_index("model")
        loso.append({"held_out_seed": held, "selected_on_other_two": pick,
                     "heldout_criterion_selected": te.loc[pick, "criterion"],
                     "heldout_criterion_full_selection": te.loc[best["model"], "criterion"],
                     "heldout_best_possible": te["criterion"].max()})
    ref = json.loads((config.RESULTS_DIR / "02_dev_selection.json").read_text(encoding="utf-8"))
    out = {"n_units": int(len(units) // len(dense.CANDIDATES)),
           "criterion": "mean(MRR_TPL, MRR_PARA), dev seed 1-3",
           "candidates": {r.model: {"TPL": r.TPL, "PARA": r.PARA, "criterion": r.criterion, **stats[r.model]}
                          for r in summary.itertuples()},
           "selected": {"model": best["model"], "criterion": best["criterion"]},
           "leave_one_seed_out": loso,
           "reference_same_dev_units": {"Baseline": ref["baseline"]["criterion"],
                                        **{m: v["criterion"] for m, v in ref["selected"].items()}},
           "local_versions": {p: version(p) for p in ("numpy", "pandas")}}
    path = config.RESULTS_DIR / "18_dense_dev_selection.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
