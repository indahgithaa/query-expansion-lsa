"""Agregasi kualitas jawaban per metode (Tabel 4.57) dan analisis tambahan.

Masukan : results/05_prompt_map.csv, results/09_answer_scores_local.csv,
          results/generation/faithfulness_haiku.jsonl (juri utama), results/generation/faithfulness.jsonl (juri Qwen),
          results/generation/answers.jsonl (untuk laju jawaban "tidak tersedia")
Keluaran: results/10_answer_metrics.json

Terencana (Tabel 4.57): rata-rata Faithfulness, BERTScore F1, BLEU, ROUGE-L per metode atas 3.444 unit uji.
Eksploratif (tidak direncanakan pada Subbab 4.11): per skenario, per tipe, uji berpasangan (bootstrap berstrata,
Wilcoxon, Holm atas 3 pasangan per metrik), dan laju jawaban "tidak tersedia".
Faithfulness bernilai kosong (jawaban tanpa pernyataan atau galat juri) dikeluarkan dari rata-rata; jumlahnya
dilaporkan. Uji berpasangan Faithfulness hanya memakai unit yang bernilai pada kedua metode.

Faithfulness (keputusan 2026-12-09 di reports/DECISIONS.md): `faithfulness` = juri Claude Haiku 5.5 dengan jawaban
abstain murni (persis ABSTAIN_ONLY) dikosongkan. Sensitivitas: `faithfulness_incl_abstain` (Haiku, semua jawaban),
`faithfulness_qwen` (juri Qwen, aturan abstain sama) dan `faithfulness_qwen_incl_abstain` (nilai Qwen lama).
`judge_agreement` membandingkan kedua juri pada jawaban non-abstain (besar bias swa-penilaian Qwen).
"""
import json
import re
from collections import defaultdict

import pandas as pd
from scipy.stats import spearmanr

from qe_lsa import config
from qe_lsa.data import QTYPES
from qe_lsa.evaluate import holm, stratified_bootstrap, verdict, wilcoxon_test
from qe_lsa.pipeline import METHODS

METRICS = ("faithfulness", "bertscore_f1", "bleu", "rouge_l",
           "faithfulness_incl_abstain", "faithfulness_qwen", "faithfulness_qwen_incl_abstain")
ABSTAIN = re.compile(r"tidak tersedia", re.IGNORECASE)
ABSTAIN_ONLY = "Informasi tersebut tidak tersedia dalam konteks."   # kalimat yang diminta prompt generator
JUDGES = {"faithfulness": ("faithfulness_haiku.jsonl", "dense_faithfulness_haiku.jsonl"),
          "faithfulness_qwen": ("faithfulness.jsonl", "dense_faithfulness.jsonl")}


def add_faithfulness(df: pd.DataFrame, ans: pd.DataFrame) -> pd.DataFrame:
    """Kolom Faithfulness kedua juri, masing-masing dengan dan tanpa jawaban abstain murni."""
    G = config.RESULTS_DIR / "generation"
    only = set(ans.loc[ans["answer"].str.strip() == ABSTAIN_ONLY, "pid"])
    for col, files in JUDGES.items():
        f = pd.concat([pd.read_json(G / n, lines=True, dtype={"pid": str})[["pid", "faithfulness"]] for n in files],
                      ignore_index=True).rename(columns={"faithfulness": f"{col}_incl_abstain"})
        assert not f.pid.duplicated().any()
        df = df.merge(f, on="pid", how="left", validate="many_to_one")
        df[col] = df[f"{col}_incl_abstain"].mask(df.pid.isin(only))
    df["abstain_only"] = df.pid.isin(only)
    return df


def load() -> pd.DataFrame:
    m = pd.read_csv(config.RESULTS_DIR / "05_prompt_map.csv", dtype={"pid": str})
    s = pd.read_csv(config.RESULTS_DIR / "09_answer_scores_local.csv", dtype={"pid": str})
    df = m.merge(s, on="pid", how="left", validate="many_to_one")
    ans = pd.read_json(config.RESULTS_DIR / "generation" / "answers.jsonl", lines=True, dtype={"pid": str})
    df = add_faithfulness(df, ans)
    ans["abstain"] = ans["answer"].str.contains(ABSTAIN)
    df = df.merge(ans[["pid", "abstain"]], on="pid", how="left", validate="many_to_one")
    assert df[["bleu", "rouge_l", "bertscore_f1"]].notna().all().all()
    return df


def summary(sub: pd.DataFrame) -> dict:
    out = {"n_units": int(len(sub))}
    for k in METRICS:
        v = sub[k].dropna()
        out[k] = float(v.mean()) if len(v) else None
        out[f"{k}_n"] = int(len(v))
    out["abstain_rate"] = float(sub["abstain"].mean())
    out["abstain_only_n"] = int(sub["abstain_only"].sum())
    return out


def judge_agreement(df: pd.DataFrame, methods=METHODS) -> dict:
    """Haiku vs Qwen per jawaban unik (pid) non-abstain; selisih positif = Qwen lebih tinggi."""
    out = {}
    for name, sub in [("all", df)] + [(m, df[df.method == m]) for m in methods]:
        u = sub.drop_duplicates("pid").dropna(subset=["faithfulness", "faithfulness_qwen"])
        d = u["faithfulness_qwen"] - u["faithfulness"]
        out[name] = {"n_pid": int(len(u)), "haiku": float(u["faithfulness"].mean()),
                     "qwen": float(u["faithfulness_qwen"].mean()), "qwen_minus_haiku": float(d.mean()),
                     "qwen_higher": int((d > 0).sum()), "haiku_higher": int((d < 0).sum()), "equal": int((d == 0).sum()),
                     "spearman": float(spearmanr(u["faithfulness"], u["faithfulness_qwen"]).statistic)}
    return out


def report(df: pd.DataFrame, methods=METHODS, pairs=config.PAIRS) -> dict:
    out = {"overall": {}, "per_scenario": defaultdict(dict), "per_qtype": defaultdict(dict), "significance": {}}
    for meth in methods:
        sm = df[df.method == meth]
        out["overall"][meth] = summary(sm)
        for scen in ("TPL", "PARA"):
            out["per_scenario"][scen][meth] = summary(sm[sm.scenario == scen])
        for t in QTYPES:
            out["per_qtype"][t][meth] = summary(sm[sm.qtype == t])

    for k in METRICS:
        wide = df.pivot_table(index=["seed", "scenario", "qid"], columns="method", values=k,
                              dropna=False).reset_index().sort_values(["seed", "scenario", "qid"])
        tests = []
        for a, b in pairs:
            ok = wide[a].notna() & wide[b].notna()
            if ok.sum() == 0:
                continue
            sub = wide[ok]
            d = (sub[a] - sub[b]).to_numpy(dtype=float)
            strata = (sub["seed"].astype(str) + "|" + sub["scenario"]).to_numpy()
            lo, hi = stratified_bootstrap(d, strata)
            tests.append({"pair": f"{a} vs {b}", "n": int(ok.sum()), "delta": float(d.mean()), "ci95": [lo, hi],
                          "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
                          **wilcoxon_test(d)})
        for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = p_adj
            t["significant"] = verdict(p_adj, tuple(t["ci95"]))
        out["significance"][k] = tests
    return out


def main():
    df = load()
    out = report(df)
    out["judge_agreement"] = judge_agreement(df)
    path = config.RESULTS_DIR / "10_answer_metrics.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"overall": out["overall"], "significance": out["significance"],
                      "judge_agreement": out["judge_agreement"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
