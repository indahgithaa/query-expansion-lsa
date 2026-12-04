"""Analisis eksploratif: LSA-QE vs Dense pada unit yang chunk acuannya terpotong oleh e5 (keputusan 2026-12-03).

Chunk terpotong = panjang token "passage: " + teks (tokenizer e5-base revisi terkunci, dengan token khusus) > 512,
sama dengan perhitungan n_truncated di notebook embedding. Jumlahnya harus sama dengan metadata Kaggle
(results/dense_cache/e5-base_{dev,test}.json). Uji per kelompok: LSA-QE vs Dense, bootstrap berstrata, Wilcoxon,
Holm atas 2 kelompok. C1 utama, seluruh data pembanding.

Masukan : results/04_test_runs.jsonl, results/20_dense_test_runs.jsonl, results/dense_cache/e5-base_{dev,test}.json
Keluaran: results/28_truncation_analysis.json
"""
import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from qe_lsa import config, dense
from qe_lsa.data import load_corpus
from qe_lsa.evaluate import holm, stratified_bootstrap, verdict, wilcoxon_test
from qe_lsa.split import split_documents

METHODS4 = ("Baseline", "RM3", "LSA-QE", "Dense")
MAX_LEN = 512


def main():
    cand = dense.CANDIDATES["e5-base"]
    tok = AutoTokenizer.from_pretrained(cand["name"], revision=cand["revision"])
    corpus = load_corpus()
    chunks = [c for cs in corpus.chunks.values() for c in cs]
    lens = tok([cand["passage_prefix"] + c.text for c in chunks], add_special_tokens=True,
               truncation=False)["input_ids"]
    n_tok = {c.cid: len(x) for c, x in zip(chunks, lens)}
    truncated = {cid for cid, n in n_tok.items() if n > MAX_LEN}

    rows = []
    for f in ("04_test_runs.jsonl", "20_dense_test_runs.jsonl"):
        for line in (config.RESULTS_DIR / f).open(encoding="utf-8"):
            r = json.loads(line)
            rows.append({k: r[k] for k in ("seed", "scenario", "qid", "qtype", "doc_id", "method", "rank", "ref_cid")})
    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["seed", "scenario", "qid", "doc_id", "ref_cid"], columns="method",
                          values="rank").reset_index().sort_values(["seed", "scenario", "qid"])
    assert len(wide) == 3444 and wide[list(METHODS4)].notna().all().all()
    wide["truncated"] = wide.ref_cid.isin(truncated)
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    # pemeriksaan definisi: yang di-embed hanya chunk laporan validasi seed 1-3 dan laporan uji
    embedded = {c.cid for d in dev_docs | set(wide.doc_id) for c in corpus.chunks[d]}
    kaggle = sum(json.loads((dense.CACHE_DIR / f"e5-base_{p}.json").read_text(encoding="utf-8"))["n_truncated"]
                 for p in ("dev", "test"))
    assert len(truncated & embedded) == kaggle, (len(truncated & embedded), kaggle)

    out = {"n_embedded_chunks": len(embedded), "n_truncated_embedded": len(truncated & embedded),
           "kaggle_n_truncated": kaggle, "max_tokens_embedded": max(n_tok[c] for c in embedded)}
    for name, sub in (("clean_C1", wide[~wide.doc_id.isin(dev_docs)]), ("all_units", wide)):
        res, tests = {}, []
        for grp, g in (("acuan_terpotong", sub[sub.truncated]), ("acuan_tidak_terpotong", sub[~sub.truncated])):
            rr = {m: 1.0 / g[m].to_numpy(dtype=float) for m in METHODS4}
            res[grp] = {"n_units": int(len(g)), "n_ref_chunks": int(g.ref_cid.nunique()),
                        "mrr": {m: float(rr[m].mean()) if len(g) else None for m in METHODS4}}
            if len(g) == 0:
                continue                      # kelompok kosong: tidak ada yang diuji
            d = rr["LSA-QE"] - rr["Dense"]
            strata = (g["seed"].astype(str) + "|" + g["scenario"]).to_numpy()
            lo, hi = stratified_bootstrap(d, strata)
            t = {"group": grp, "pair": "LSA-QE vs Dense", "n": int(len(d)), "delta_mrr": float(d.mean()),
                 "ci95": [lo, hi], "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                 "ties": int((d == 0).sum()), **wilcoxon_test(d)}
            tests.append(t)
        for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = p_adj
            t["significant"] = verdict(p_adj, tuple(t["ci95"]))
        out[name] = {"groups": res, "tests": tests}

    path = config.RESULTS_DIR / "28_truncation_analysis.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"chunk di-embed: {len(embedded)}, terpotong {len(truncated & embedded)} (Kaggle {kaggle}), "
          f"token maks {out['max_tokens_embedded']}")
    for name in ("clean_C1", "all_units"):
        print(f"== {name}")
        for grp, r in out[name]["groups"].items():
            print(f"   {grp}: {r['n_units']} unit, {r['n_ref_chunks']} chunk acuan, MRR "
                  + ", ".join(f"{m} {'-' if v is None else f'{v:.4f}'}" for m, v in r["mrr"].items()))
        for t in out[name]["tests"]:
            print(f"   [{t['group']}] LSA-QE vs Dense: delta {t['delta_mrr']:+.4f} CI [{t['ci95'][0]:+.4f}, "
                  f"{t['ci95'][1]:+.4f}] menang/kalah/seri {t['wins']}/{t['losses']}/{t['ties']} "
                  f"p_Holm {t['p_holm']:.3g} signifikan {t['significant']}")


if __name__ == "__main__":
    main()
