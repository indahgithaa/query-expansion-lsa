"""Sampel evaluasi manusia (ahli gizi) untuk kualitas jawaban. Analisis tambahan, tidak direncanakan pada Bab 4.

Masukan : results/05_prompt_map.csv, kaggle/input/prompts.jsonl (pertanyaan, jawaban acuan),
          results/generation/answers.jsonl
Keluaran: results/11_human_eval_items.csv  (isi kuesioner, tanpa nama metode, untuk dikirim ke ahli)
          results/11_human_eval_key.csv    (kunci label A/B/C -> metode, JANGAN dikirim ke ahli)

Aturan sampel (ditetapkan sebelum penilaian, tidak melihat skor metrik apa pun):
- 40 unit uji: 5 per tipe pertanyaan (8 tipe), skenario seimbang 20 TPL / 20 PARA, setiap qid hanya sekali.
- Unit yang ketiga jawabannya identik secara teks dikeluarkan (tidak ada yang bisa dibandingkan; 370 dari 3.444
  unit). Pengeluaran ini netral terhadap metode karena ketiganya seri.
- Urutan jawaban A/B/C diacak per unit sehingga penilai tidak tahu metode asalnya.
- Tanda markdown "**" dihapus dari semua jawaban agar mudah dibaca; isi tidak diubah.
"""
import csv
import json

import numpy as np
import pandas as pd

from qe_lsa import config
from qe_lsa.data import QTYPES
from qe_lsa.pipeline import METHODS

SAMPLE_SEED = 20261126
PER_TYPE = 5


def main():
    rng = np.random.default_rng(SAMPLE_SEED)
    m = pd.read_csv(config.RESULTS_DIR / "05_prompt_map.csv", dtype={"pid": str})
    wide = m.pivot_table(index=["seed", "scenario", "qid", "qtype"], columns="method", values="pid",
                         aggfunc="first").reset_index().sort_values(["qtype", "seed", "scenario", "qid"])
    answers = {}
    for line in (config.RESULTS_DIR / "generation" / "answers.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        answers[r["pid"]] = r["answer"].replace("**", "").strip()
    prompts = {}
    for line in (config.ROOT / "kaggle" / "input" / "prompts.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        prompts[r["pid"]] = (r["question"], r["reference"])

    same = wide.apply(lambda w: len({answers[w[k]] for k in METHODS}) == 1, axis=1)
    pool = wide[~same].reset_index(drop=True)

    chosen, used_qid = [], set()
    for i, t in enumerate(QTYPES):
        n_tpl = 3 if i % 2 == 0 else 2  # total 20 TPL / 20 PARA
        for scen, n in (("TPL", n_tpl), ("PARA", PER_TYPE - n_tpl)):
            cand = pool[(pool.qtype == t) & (pool.scenario == scen) & (~pool.qid.isin(used_qid))]
            order = rng.permutation(len(cand))
            for j in order:
                row = cand.iloc[j]
                if row.qid in used_qid:
                    continue
                chosen.append(row)
                used_qid.add(row.qid)
                if sum(1 for c in chosen if c.qtype == t and c.scenario == scen) == n:
                    break

    items, key = [], []
    for no, row in enumerate(chosen, 1):
        q, ref = prompts[row["Baseline"]]
        perm = rng.permutation(len(METHODS))
        for lab, idx in zip("ABC", perm):
            meth = METHODS[idx]
            items.append({"no": no, "item_id": f"S{no:02d}", "qtype": row.qtype, "question": q, "reference": ref,
                          "label": lab, "answer": answers[row[meth]]})
            key.append({"item_id": f"S{no:02d}", "label": lab, "method": meth, "pid": row[meth],
                        "seed": int(row.seed), "scenario": row.scenario, "qid": int(row.qid), "qtype": row.qtype})

    for name, rows in (("11_human_eval_items.csv", items), ("11_human_eval_key.csv", key)):
        with (config.RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    k = pd.DataFrame(key).drop_duplicates("item_id")
    print(f"unit: {len(chosen)}, jawaban: {len(items)}, unit identik dikeluarkan: {int(same.sum())}")
    print(k.groupby(["qtype", "scenario"]).size().unstack(fill_value=0))
    print("panjang jawaban (karakter) maks:", max(len(r["answer"]) for r in items),
          "median:", int(np.median([len(r["answer"]) for r in items])))


if __name__ == "__main__":
    main()
