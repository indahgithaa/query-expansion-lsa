"""C2: uji signifikansi MRR di tingkat laporan (keputusan 2026-11-30 di reports/DECISIONS.md).

Per laporan: rata-rata selisih RR atas semua unit ujinya (lintas seed dan skenario). Uji antarlaporan: bootstrap
biasa (satu strata), Wilcoxon dua sisi, Holm atas 3 pasangan, kriteria dua syarat. Dijalankan pada subset bersih
C1 (utama) dan seluruh data uji (pembanding).

Masukan : results/04_test_runs.jsonl
Keluaran: results/14_doc_level_test.json
"""
import json

import numpy as np
import pandas as pd

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.evaluate import holm, stratified_bootstrap, verdict, wilcoxon_test
from qe_lsa.pipeline import METHODS
from qe_lsa.split import split_documents


def doc_level(wide: pd.DataFrame, methods=METHODS, pairs=config.PAIRS) -> dict:
    rr = wide.assign(**{m: 1.0 / wide[m].astype(float) for m in methods})
    per_doc = rr.groupby("doc_id", sort=True)[list(methods)].mean()
    out = {"n_docs": int(len(per_doc)), "n_units": int(len(wide)),
           "units_per_doc": {"min": int(wide.groupby("doc_id").size().min()),
                             "median": float(wide.groupby("doc_id").size().median()),
                             "max": int(wide.groupby("doc_id").size().max())},
           "mrr_macro_by_doc": {m: float(per_doc[m].mean()) for m in methods}, "significance": []}
    tests = []
    for a, b in pairs:
        d = (per_doc[a] - per_doc[b]).to_numpy()
        lo, hi = stratified_bootstrap(d, np.zeros(len(d), dtype=int))
        tests.append({"pair": f"{a} vs {b}", "delta_mrr": float(d.mean()), "ci95": [lo, hi],
                      "docs_better": int((d > 0).sum()), "docs_worse": int((d < 0).sum()),
                      "docs_tied": int((d == 0).sum()), **wilcoxon_test(d)})
    for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p_adj
        t["significant"] = verdict(p_adj, tuple(t["ci95"]))
    out["significance"] = tests
    return out


def main():
    runs = pd.read_json(config.RESULTS_DIR / "04_test_runs.jsonl", lines=True)
    wide = runs.pivot_table(index=["seed", "scenario", "qid", "doc_id"], columns="method",
                            values="rank").reset_index().sort_values(["seed", "scenario", "qid"])
    corpus = load_corpus()
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    out = {"clean_C1": doc_level(wide[~wide.doc_id.isin(dev_docs)]), "all_units": doc_level(wide)}

    path = config.RESULTS_DIR / "14_doc_level_test.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, r in out.items():
        print(f"== {name}: {r['n_docs']} laporan, {r['n_units']} unit, unit/laporan {r['units_per_doc']}")
        print("   MRR makro per laporan:", {m: round(v, 4) for m, v in r["mrr_macro_by_doc"].items()})
        for t in r["significance"]:
            print(f"   {t['pair']}: delta {t['delta_mrr']:+.4f} CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                  f"lebih baik/buruk/seri {t['docs_better']}/{t['docs_worse']}/{t['docs_tied']} "
                  f"p {t['p']:.3g} p_Holm {t['p_holm']:.3g} signifikan {t['significant']}")


if __name__ == "__main__":
    main()
