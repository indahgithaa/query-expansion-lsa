"""Pembagian pasangan metode untuk evaluasi ahli gizi berpasangan (keputusan 2026-12-02 di reports/DECISIONS.md).

Ditetapkan sebelum jawaban Dense tersedia. 40 unit = sampel results/11_human_eval_key.csv (seed 20261126).
Setiap soal: LSA-QE dan satu pembanding (BM25 atau Dense). Syarat pembagian (seed 20261202, pengambilan ulang acak
sampai terpenuhi):
- per tipe pertanyaan (5 soal) 3/2; empat tipe mendapat 3 soal BM25, empat tipe 3 soal Dense (total 20/20);
- tiap pasangan 10 TPL / 10 PARA;
- LSA-QE tampil sebagai A pada tepat 10 soal per pasangan.

Keluaran: results/25_human_eval_pairs.csv (kunci; JANGAN dikirim ke ahli)
"""
import numpy as np
import pandas as pd

from qe_lsa import config
from qe_lsa.data import QTYPES

PAIR_SEED = 20261202
COMPARATORS = ("Baseline", "Dense")
MAX_TRIES = 100_000


def main():
    rng = np.random.default_rng(PAIR_SEED)
    key = pd.read_csv(config.RESULTS_DIR / "11_human_eval_key.csv")
    units = key.drop_duplicates("item_id")[["item_id", "seed", "scenario", "qid", "qtype"]].sort_values("item_id")
    assert len(units) == 40 and (units.groupby("qtype").size() == 5).all()
    by_type = {t: units[units.qtype == t].item_id.tolist() for t in QTYPES}
    for tries in range(1, MAX_TRIES + 1):
        heavy = set(rng.permutation(QTYPES)[:4].tolist())  # tipe yang mendapat 3 soal BM25
        comp = {}
        for t in QTYPES:
            n_base = 3 if t in heavy else 2
            ids = rng.permutation(by_type[t]).tolist()
            comp |= {i: COMPARATORS[0] for i in ids[:n_base]} | {i: COMPARATORS[1] for i in ids[n_base:]}
        u = units.assign(comparator=units.item_id.map(comp))
        if (u.groupby(["comparator", "scenario"]).size() == 10).all():
            break
    else:
        raise SystemExit("syarat pembagian tidak terpenuhi")
    u["lsaqe_is_A"] = False
    for c in COMPARATORS:
        idx = u.index[u.comparator == c]
        u.loc[rng.permutation(idx)[:10], "lsaqe_is_A"] = True
    u["method_A"] = np.where(u.lsaqe_is_A, "LSA-QE", u.comparator)
    u["method_B"] = np.where(u.lsaqe_is_A, u.comparator, "LSA-QE")
    u["pair"] = "LSA-QE vs " + u.comparator
    out = u[["item_id", "seed", "scenario", "qid", "qtype", "pair", "method_A", "method_B"]]
    out.to_csv(config.RESULTS_DIR / "25_human_eval_pairs.csv", index=False)
    print(f"percobaan acak: {tries}")
    print(out.groupby(["pair", "scenario"]).size().unstack())
    print(out.groupby(["qtype", "pair"]).size().unstack())
    print(out.assign(lsa_A=out.method_A == "LSA-QE").groupby("pair").lsa_A.sum())


if __name__ == "__main__":
    main()
