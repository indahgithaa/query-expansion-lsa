"""Evaluasi pembanding Dense (keputusan 2026-12-02 di reports/DECISIONS.md). Analisis tambahan.

Metrik dan prosedur uji sama dengan scripts/07_eval_retrieval.py (tingkat unit) dan scripts/14_doc_level_test.py
(tingkat laporan, C2). Keluarga uji terpisah: Dense vs Baseline, LSA-QE vs Dense, RM3 vs Dense, Holm atas 3 pasangan
ini. Dilaporkan pada subset bersih C1 (utama) dan seluruh data uji (pembanding).

Masukan : results/04_test_runs.jsonl, results/20_dense_test_runs.jsonl
Keluaran: results/21_dense_comparison.json
"""
import importlib.util
import json

import pandas as pd

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.split import split_documents

METHODS4 = ("Baseline", "RM3", "LSA-QE", "Dense")
DENSE_PAIRS = (("Dense", "Baseline"), ("LSA-QE", "Dense"), ("RM3", "Dense"))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    lock = json.loads((config.ROOT / "config" / "locked_dense.json").read_text(encoding="utf-8"))
    assert [tuple(p) for p in lock["test"]["pairs"]] == list(DENSE_PAIRS)
    runs = pd.concat([pd.read_json(config.RESULTS_DIR / f, lines=True)
                      for f in ("04_test_runs.jsonl", "20_dense_test_runs.jsonl")], ignore_index=True)
    wide = runs.pivot_table(index=["seed", "scenario", "qid", "qtype", "doc_id"], columns="method",
                            values="rank").reset_index().sort_values(["seed", "scenario", "qid"]).reset_index(drop=True)
    assert wide[list(METHODS4)].notna().all().all() and len(wide) == 3444
    corpus = load_corpus()
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    retr, doc = _script("07_eval_retrieval"), _script("14_doc_level_test")

    out = {"model": {k: lock[k] for k in ("model_key", "name", "revision", "dev_criterion")},
           "pairs": [f"{a} vs {b}" for a, b in DENSE_PAIRS]}
    for name, sub in (("clean_C1", wide[~wide.doc_id.isin(dev_docs)]), ("all_units", wide)):
        sub = sub.reset_index(drop=True)
        out[name] = {"units": retr.report(sub, METHODS4, DENSE_PAIRS),
                     "doc_level": doc.doc_level(sub, METHODS4, DENSE_PAIRS)}

    path = config.RESULTS_DIR / "21_dense_comparison.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("model:", out["model"])
    for name in ("clean_C1", "all_units"):
        u, d = out[name]["units"], out[name]["doc_level"]
        print(f"== {name}: {u['n_units']} unit, {d['n_docs']} laporan")
        for m in METHODS4:
            o = u["overall"][m]
            print(f"   {m:8s} MRR {o['mrr']:.4f} R@1 {o['r@1']:.4f} R@5 {o['r@5']:.4f} R@10 {o['r@10']:.4f} "
                  f"nDCG@10 {o['ndcg10']:.4f} | TPL {u['robustness'][m]['mrr_tpl']:.4f} "
                  f"PARA {u['robustness'][m]['mrr_para']:.4f}")
        for level, r in (("unit", u), ("laporan", d)):
            for t in r["significance"]:
                print(f"   [{level}] {t['pair']}: delta {t['delta_mrr']:+.4f} CI [{t['ci95'][0]:+.4f}, "
                      f"{t['ci95'][1]:+.4f}] p_Holm {t['p_holm']:.3g} signifikan {t['significant']}")


if __name__ == "__main__":
    main()
