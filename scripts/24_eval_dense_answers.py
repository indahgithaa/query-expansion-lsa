"""Kualitas jawaban dengan pembanding Dense (keputusan 2026-12-02 di reports/DECISIONS.md). Analisis tambahan.

Prosedur sama dengan scripts/10_eval_answers.py; keluarga uji Dense: Dense vs Baseline, LSA-QE vs Dense, RM3 vs Dense
(Holm atas 3 pasangan per metrik). Faithfulness Dense belum dinilai (menunggu keputusan juri), sehingga uji
Faithfulness yang melibatkan Dense dilewati sampai nilainya tersedia di results/generation/dense_faithfulness.jsonl.
Dilaporkan pada subset bersih C1 (utama) dan seluruh data uji (pembanding).

Masukan : results/05_prompt_map.csv, results/22_dense_prompt_map.csv, results/09_answer_scores_local.csv,
          results/23_dense_answer_scores.csv, results/generation/{answers,dense_answers,faithfulness}.jsonl,
          results/generation/dense_faithfulness.jsonl (opsional)
Keluaran: results/24_dense_answer_metrics.json
"""
import importlib.util
import json

import numpy as np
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


def load(ans_mod) -> pd.DataFrame:
    R, G = config.RESULTS_DIR, config.RESULTS_DIR / "generation"
    m = pd.concat([pd.read_csv(R / f, dtype={"pid": str}) for f in ("05_prompt_map.csv", "22_dense_prompt_map.csv")],
                  ignore_index=True)
    s = pd.concat([pd.read_csv(R / f, dtype={"pid": str})
                   for f in ("09_answer_scores_local.csv", "23_dense_answer_scores.csv")], ignore_index=True)
    assert not s.pid.duplicated().any()
    df = m.merge(s, on="pid", how="left", validate="many_to_one")
    faith = [pd.read_json(G / f, lines=True, dtype={"pid": str})[["pid", "faithfulness"]]
             for f in ("faithfulness.jsonl", "dense_faithfulness.jsonl") if (G / f).exists()]
    f = pd.concat(faith, ignore_index=True)
    assert not f.pid.duplicated().any()
    df = df.merge(f, on="pid", how="left", validate="many_to_one")
    if not (G / "dense_faithfulness.jsonl").exists():
        # tanpa penilaian Dense lengkap, hanya prompt yang dipakai ulang (bukan sampel acak) yang bernilai;
        # Faithfulness Dense dikosongkan agar rata-rata dan uji tidak dihitung dari subset tersebut
        df.loc[df.method == "Dense", "faithfulness"] = np.nan
    ans = pd.concat([pd.read_json(G / f, lines=True, dtype={"pid": str})
                     for f in ("answers.jsonl", "dense_answers.jsonl")], ignore_index=True)
    assert not ans.pid.duplicated().any()
    ans["abstain"] = ans["answer"].str.contains(ans_mod.ABSTAIN)
    df = df.merge(ans[["pid", "abstain"]], on="pid", how="left", validate="many_to_one")
    assert df[["bleu", "rouge_l", "bertscore_f1", "abstain"]].notna().all().all()
    assert df.groupby("method").size().to_dict() == {m: 3444 for m in METHODS4}
    return df


def main():
    ans_mod = _script("10_eval_answers")
    df = load(ans_mod)
    corpus = load_corpus()
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    doc_of = {q.qid: q.doc_id for q in corpus.qas}
    df["doc_id"] = df.qid.map(doc_of)
    faith_dense = int(df.loc[df.method == "Dense", "faithfulness"].notna().sum())
    out = {"pairs": [f"{a} vs {b}" for a, b in DENSE_PAIRS], "dense_faithfulness_available": faith_dense}
    for name, sub in (("clean_C1", df[~df.doc_id.isin(dev_docs)]), ("all_units", df)):
        out[name] = ans_mod.report(sub.reset_index(drop=True), METHODS4, DENSE_PAIRS)
        out[name]["n_units_per_method"] = int(len(sub) // len(METHODS4))

    path = config.RESULTS_DIR / "24_dense_answer_metrics.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Faithfulness Dense tersedia: {faith_dense} unit")
    for name in ("clean_C1", "all_units"):
        r = out[name]
        print(f"== {name}: {r['n_units_per_method']} unit per metode")
        for m in METHODS4:
            o = r["overall"][m]
            fa = "-" if o["faithfulness"] is None else f"{o['faithfulness']:.4f}"
            print(f"   {m:8s} Faith {fa} BERTScore {o['bertscore_f1']:.4f} BLEU {o['bleu']:.4f} "
                  f"ROUGE-L {o['rouge_l']:.4f} tidak-tersedia {o['abstain_rate']:.3f}")
        for k, tests in r["significance"].items():
            for t in tests:
                print(f"   [{k}] {t['pair']}: delta {t['delta']:+.4f} CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                      f"p_Holm {t['p_holm']:.3g} signifikan {t['significant']}")


if __name__ == "__main__":
    main()
