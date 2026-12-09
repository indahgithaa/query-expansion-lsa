"""C1: hasil utama pada subset bersih (keputusan 2026-11-30 di reports/DECISIONS.md).

Subset bersih = unit uji (seed 1–10) dari laporan yang tidak pernah menjadi data validasi pada seed penyetelan
(config.TUNING_SEEDS). Konfigurasi dan prosedur uji sama dengan scripts/07_eval_retrieval.py dan
scripts/10_eval_answers.py; hanya himpunan unitnya yang dibatasi.

Masukan : results/04_test_runs.jsonl, masukan scripts/10_eval_answers.py
Keluaran: results/13_clean_subset.json
"""
import importlib.util
import json

import pandas as pd

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.split import split_documents


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    corpus = load_corpus()
    dev_docs = sorted({d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]})

    runs = pd.read_json(config.RESULTS_DIR / "04_test_runs.jsonl", lines=True)
    unit_doc = runs[["seed", "scenario", "qid", "doc_id"]].drop_duplicates()
    assert not unit_doc.duplicated(["seed", "scenario", "qid"]).any()
    clean_units = unit_doc[~unit_doc.doc_id.isin(dev_docs)]
    keys = ["seed", "scenario", "qid"]

    retr = _script("07_eval_retrieval")
    wide = retr.load_wide(runs).merge(clean_units[keys], on=keys, how="inner")
    out = {"definition": "unit uji dari laporan yang tidak pernah menjadi data validasi pada seed "
                         f"{config.TUNING_SEEDS}",
           "n_dev_docs_excluded": len(dev_docs), "dev_docs_excluded": dev_docs,
           "n_units_all": int(len(unit_doc)), "n_units_clean": int(len(clean_units)),
           "n_docs_clean": int(clean_units.doc_id.nunique()),
           "units_per_seed": {int(k): int(v) for k, v in clean_units.groupby("seed").size().items()},
           "retrieval": retr.report(wide)}

    ans = _script("10_eval_answers")
    df = ans.load().merge(clean_units[keys], on=keys, how="inner")
    out["answers"] = ans.report(df)
    out["answers"]["judge_agreement"] = ans.judge_agreement(df)

    path = config.RESULTS_DIR / "13_clean_subset.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"laporan validasi seed {config.TUNING_SEEDS}: {len(dev_docs)}; unit bersih {len(clean_units)} dari "
          f"{len(unit_doc)} ({len(clean_units) / len(unit_doc):.1%}), laporan {out['n_docs_clean']}")
    print("unit per seed:", out["units_per_seed"])
    print(json.dumps({"retrieval_overall_mrr": {m: v["mrr"] for m, v in out["retrieval"]["overall"].items()},
                      "retrieval_significance": out["retrieval"]["significance"],
                      "answers_overall": out["answers"]["overall"],
                      "answers_significance": out["answers"]["significance"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
