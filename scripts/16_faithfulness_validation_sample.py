"""Sampel validasi juri Faithfulness oleh ahli (keputusan 2026-12-01 di reports/DECISIONS.md). Analisis tambahan.

Aturan sampel (ditetapkan sebelum penilaian):
- Populasi: jawaban unit uji subset bersih C1 (ketiga metode) yang Faithfulness-nya bernilai.
- Strata menurut skor juri: 10 jawaban skor = 1 dan 10 jawaban skor < 1; setiap qid hanya sekali.
- Dari setiap jawaban diambil paling banyak 5 pernyataan juri (semua bila <= 5): semua pernyataan bervonis 0
  didahulukan (acak bila > 5), sisanya diisi acak dari pernyataan bervonis 1; urutan asli dipertahankan
  (revisi 2026-12-01 sebelum penilaian, lihat DECISIONS.md).
- Satu task Label Studio = satu pernyataan; konteks = lima chunk yang sama dengan masukan juri.
- Vonis juri, skor, dan metode tidak ikut diunggah; kuncinya di results/16_faith_val_key.csv.

Masukan : results/04_test_runs.jsonl, results/05_prompt_map.csv, results/generation/faithfulness.jsonl, korpus
Keluaran: results/16_faith_val_tasks.json, results/16_faith_val_key.csv, results/16_faith_val_config.xml,
          results/16_faith_val_instructions.html
"""
import csv
import importlib.util
import json

import numpy as np
import pandas as pd

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.split import split_documents

SAMPLE_SEED = 20261201
PER_STRATUM = 10
MAX_STATEMENTS = 5
BOX = "border:1px solid #c9c9c9; border-radius:6px; padding:12px; margin-bottom:16px"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CONFIG = f"""<View>
<Header value="Jawaban $answer_id, pernyataan $statement_no dari $n_statements" size="3"/>
<View style="{BOX}; background:#fff8e6">
<Header value="Pernyataan yang dinilai" size="5"/><Text name="statement" value="$statement"/>
<Header value="Apakah pernyataan ini didukung oleh konteks di bawah?" size="6"/>
<Choices name="support" toName="statement" choice="single-radio" showInline="true" required="true"
 requiredMessage="Penilaian pernyataan belum diisi">
<Choice value="Didukung konteks"/><Choice value="Tidak didukung konteks"/><Choice value="Tidak dapat dinilai"/>
</Choices>
<Header value="Catatan (opsional)" size="6"/>
<TextArea name="catatan" toName="statement" rows="2" maxSubmissions="1" editable="true"/>
</View>
<View style="{BOX}; background:#f4f6fb">
<Header value="Pertanyaan" size="5"/><Text name="question" value="$question"/>
<Header value="Jawaban sistem (untuk rujukan)" size="5"/><Text name="answer" value="$answer"/>
</View>
<View style="{BOX}">
<Header value="Konteks: lima potongan laporan yang diberikan kepada sistem" size="4"/>
<Header value="[1]" size="6"/><Text name="ctx1" value="$ctx1"/>
<Header value="[2]" size="6"/><Text name="ctx2" value="$ctx2"/>
<Header value="[3]" size="6"/><Text name="ctx3" value="$ctx3"/>
<Header value="[4]" size="6"/><Text name="ctx4" value="$ctx4"/>
<Header value="[5]" size="6"/><Text name="ctx5" value="$ctx5"/>
</View>
</View>
"""

INSTRUCTIONS = """<h3>Validasi Penilaian Kesesuaian Jawaban dengan Konteks</h3>
<p>Bagian ini memeriksa penilai otomatis yang mengukur apakah jawaban sistem hanya memuat informasi dari konteks
(potongan laporan asuhan gizi yang diberikan kepada sistem). Penilai otomatis memecah setiap jawaban menjadi
beberapa pernyataan pendek. Bapak/Ibu diminta menilai setiap pernyataan tersebut.</p>
<ol>
<li>Setiap layar memuat satu pernyataan, pertanyaan, jawaban sistem, dan lima potongan konteks. Beberapa layar
berurutan berasal dari jawaban yang sama sehingga konteksnya sama.</li>
<li>Pilih <b>Didukung konteks</b> bila isi pernyataan dapat disimpulkan langsung dari konteks, dan <b>Tidak didukung
konteks</b> bila tidak ada di konteks atau bertentangan dengannya.</li>
<li>Yang dinilai hanya kesesuaian dengan konteks, bukan kebenaran klinis. Pernyataan yang benar menurut pengetahuan
gizi tetapi tidak ada di konteks tetap dinilai <b>Tidak didukung konteks</b>.</li>
<li>Pernyataan seperti "informasi tidak tersedia dalam konteks" dinilai Didukung bila konteks memang tidak memuat
informasi itu, dan Tidak didukung bila konteks ternyata memuatnya.</li>
<li>Pernyataan ditampilkan dalam bahasa Inggris sebagaimana dihasilkan penilai otomatis. Pilih <b>Tidak dapat
dinilai</b> hanya bila maknanya tidak jelas.</li>
</ol>
"""


def main():
    rng = np.random.default_rng(SAMPLE_SEED)
    corpus = load_corpus()
    dev_docs = {d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]}
    runs = pd.read_json(config.RESULTS_DIR / "04_test_runs.jsonl", lines=True)
    clean = runs.loc[~runs.doc_id.isin(dev_docs), ["seed", "scenario", "qid"]].drop_duplicates()
    pm = pd.read_csv(config.RESULTS_DIR / "05_prompt_map.csv", dtype={"pid": str})
    pm = pm.merge(clean, on=["seed", "scenario", "qid"], how="inner")
    qid_of = pm.drop_duplicates("pid").set_index("pid")[["qid", "method", "seed", "scenario"]]

    faith = pd.read_json(config.RESULTS_DIR / "generation" / "faithfulness.jsonl", lines=True, dtype={"pid": str})
    faith = faith[faith.error.isna() & faith.pid.isin(qid_of.index)].sort_values("pid").reset_index(drop=True)
    inputs = {r["pid"]: r for r in _script("08_kaggle_faithfulness").build_inputs()}

    strata = [("skor = 1", faith[faith.faithfulness == 1]), ("skor < 1", faith[faith.faithfulness < 1])]
    chosen, used_qid = [], set()
    for name, pool in strata:
        n = 0
        for j in rng.permutation(len(pool)):
            row = pool.iloc[j]
            q = int(qid_of.loc[row.pid, "qid"])
            if q in used_qid:
                continue
            chosen.append((name, row))
            used_qid.add(q)
            n += 1
            if n == PER_STRATUM:
                break
    order = rng.permutation(len(chosen))  # urutan tampil acak agar strata tidak berurutan

    tasks, key = [], []
    for k, idx in enumerate(order, 1):
        stratum, row = chosen[idx]
        inp = inputs[row.pid]
        n_all = len(row.statements)
        zeros = [i for i, v in enumerate(row.verdicts) if int(v["verdict"]) == 0]
        ones = [i for i, v in enumerate(row.verdicts) if int(v["verdict"]) == 1]
        pick = rng.permutation(zeros)[:MAX_STATEMENTS].tolist()
        pick += rng.permutation(ones)[:min(MAX_STATEMENTS, n_all) - len(pick)].tolist()
        pick = sorted(int(i) for i in pick)
        aid = f"F{k:02d}"
        for s_no, s_idx in enumerate(pick, 1):
            data = {"answer_id": aid, "statement_no": s_no, "n_statements": len(pick),
                    "statement": row.statements[s_idx], "question": inp["question"], "answer": inp["answer"],
                    **{f"ctx{c + 1}": inp["contexts"][c] for c in range(5)}}
            tasks.append({"data": data})
            meta = qid_of.loc[row.pid]
            key.append({"answer_id": aid, "statement_no": s_no, "pid": row.pid, "stratum": stratum,
                        "statement_index": s_idx, "judge_verdict": int(row.verdicts[s_idx]["verdict"]),
                        "judge_faithfulness": float(row.faithfulness), "n_statements_total": n_all,
                        "method": meta.method, "seed": int(meta.seed), "scenario": meta.scenario,
                        "qid": int(meta.qid)})

    out = config.RESULTS_DIR
    (out / "16_faith_val_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n",
                                                  encoding="utf-8")
    with (out / "16_faith_val_key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    (out / "16_faith_val_config.xml").write_text(CONFIG, encoding="utf-8")
    (out / "16_faith_val_instructions.html").write_text(INSTRUCTIONS, encoding="utf-8")

    k = pd.DataFrame(key)
    pop = faith.faithfulness.lt(1).mean()
    print(f"populasi C1 bernilai: {len(faith)} jawaban, skor < 1: {pop:.1%}")
    print(f"jawaban: {k.answer_id.nunique()}, pernyataan (task): {len(k)}")
    print(k.drop_duplicates("answer_id").groupby(["stratum", "method"]).size().unstack(fill_value=0))
    print("vonis juri per strata:\n", k.groupby(["stratum", "judge_verdict"]).size().unstack(fill_value=0))
    ctx_len = [sum(len(t["data"][f"ctx{c}"]) for c in range(1, 6)) for t in tasks]
    print("panjang konteks per jawaban (karakter) median:", int(np.median(ctx_len)), "maks:", max(ctx_len))


if __name__ == "__main__":
    main()
