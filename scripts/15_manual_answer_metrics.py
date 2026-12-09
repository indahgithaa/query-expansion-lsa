"""Perhitungan manual metrik kualitas jawaban (BLEU, ROUGE-L, BERTScore, Faithfulness) pada satu jawaban.

Aturan pemilihan contoh (ditetapkan sebelum jawaban dilihat): unit yang sama dengan contoh perhitungan manual
retrieval, yaitu qid 63 skenario TPL, pada seed pertama tempat unit itu menjadi data uji (seed 2), metode LSA-QE.
Setiap nilai antara dihitung ulang dari rumus lalu dicocokkan dengan skor yang tersimpan.

Faithfulness memakai juri utama Claude Haiku 5.5 (keputusan 2026-12-09 di reports/DECISIONS.md); jawaban abstain murni
bernilai kosong sesuai scripts/10_eval_answers.py. Jawaban acuan diambil dari dataset QA seperti scripts/05_build_prompts.py.

Masukan : results/05_prompt_map.csv, results/04_test_runs.jsonl, korpus dan dataset QA,
          results/generation/answers.jsonl, results/generation/faithfulness_haiku.jsonl,
          results/09_answer_scores_local.csv
Keluaran: results/15_manual_answer_metrics.md, results/15_manual_answer_metrics.json
"""
import importlib.util
import json
import math
from collections import Counter, defaultdict

import pandas as pd

from qe_lsa import config
from qe_lsa.answer_metrics import bleu as bleu_lib
from qe_lsa.answer_metrics import rouge_l as rouge_lib
from qe_lsa.data import load_corpus
from qe_lsa.text import tokenize

QID, SCENARIO, METHOD = 63, "TPL", "LSA-QE"
TOL = 1e-6


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def manual_bleu(cand, ref):
    rows, prec, smooth = [], [], 1.0
    for n in range(1, 5):
        c, r = ngrams(cand, n), ngrams(ref, n)
        total = sum(c.values())
        correct = sum(min(v, r[g]) for g, v in c.items())
        matched = [" ".join(g) for g in c if r[g]]
        if correct == 0:
            smooth *= 2
            p = 1.0 / (smooth * total)
            note = f"smoothing: 1/({int(smooth)} x {total})"
        else:
            p = correct / total
            note = f"{correct}/{total}"
        prec.append(p)
        rows.append((n, total, correct, ", ".join(matched) or "-", note, f4(p)))
    c_len, r_len = len(cand), len(ref)
    bp = 1.0 if c_len >= r_len else math.exp(1 - r_len / c_len)
    score = bp * math.exp(sum(math.log(p) for p in prec) / 4)
    return {"rows": rows, "precisions": prec, "bp": bp, "c_len": c_len, "r_len": r_len, "score": score}


def lcs_table(a, b):
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            t[i][j] = t[i - 1][j - 1] + 1 if x == y else max(t[i - 1][j], t[i][j - 1])
    seq, i, j = [], len(a), len(b)
    while i and j:
        if a[i - 1] == b[j - 1]:
            seq.append(a[i - 1]); i -= 1; j -= 1
        elif t[i - 1][j] >= t[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return t, seq[::-1]


def bertscore_matrix(cand, ref):
    import torch
    from bert_score.utils import get_bert_embedding, get_model, get_tokenizer, lang2model, model2layers, sent_encode
    model_type = lang2model["id"]
    tok = get_tokenizer(model_type, False)
    model = get_model(model_type, model2layers[model_type])
    idf = defaultdict(lambda: 1.0)
    idf[tok.sep_token_id] = 0
    idf[tok.cls_token_id] = 0
    h, _, _ = get_bert_embedding([cand], model, tok, idf, device="cpu")
    r, _, _ = get_bert_embedding([ref], model, tok, idf, device="cpu")
    h = h / torch.norm(h, dim=-1, keepdim=True)
    r = r / torch.norm(r, dim=-1, keepdim=True)
    sim = torch.bmm(h, r.transpose(1, 2)).squeeze(0).double().numpy()
    h_tok = [tok.convert_ids_to_tokens(i) for i in sent_encode(tok, cand)]
    r_tok = [tok.convert_ids_to_tokens(i) for i in sent_encode(tok, ref)]
    return sim, h_tok, r_tok, model_type, model2layers[model_type]


def main():
    pm = pd.read_csv(config.RESULTS_DIR / "05_prompt_map.csv", dtype={"pid": str})
    unit = pm[(pm.qid == QID) & (pm.scenario == SCENARIO)]
    seed = int(unit.seed.min())
    unit = unit[unit.seed == seed]
    pid = unit.loc[unit.method == METHOD, "pid"].item()

    answers = {json.loads(l)["pid"]: json.loads(l)["answer"]
               for l in (config.RESULTS_DIR / "generation/answers.jsonl").open(encoding="utf-8")}
    faith = {json.loads(l)["pid"]: json.loads(l)
             for l in (config.RESULTS_DIR / "generation/faithfulness_haiku.jsonl").open(encoding="utf-8")}
    abstain_only = _script("10_eval_answers").ABSTAIN_ONLY
    stored = pd.read_csv(config.RESULTS_DIR / "09_answer_scores_local.csv", dtype={"pid": str}).set_index("pid")
    runs = pd.read_json(config.RESULTS_DIR / "04_test_runs.jsonl", lines=True)
    run = runs[(runs.seed == seed) & (runs.scenario == SCENARIO) & (runs.qid == QID) & (runs.method == METHOD)].iloc[0]
    prompt = {"question": run.question, "reference": next(q.answer for q in load_corpus().qas if q.qid == QID)}

    cand_raw, ref_raw = answers[pid], prompt["reference"]
    cand, ref = tokenize(cand_raw), tokenize(ref_raw)
    md = [f"# Perhitungan manual metrik kualitas jawaban\n",
          f"Sumber: `scripts/15_manual_answer_metrics.py`. Unit: qid {QID}, skenario {SCENARIO}, seed {seed} "
          f"(data uji), metode {METHOD}, pid `{pid}`, laporan {run.doc_id}, chunk acuan {run.ref_cid} "
          f"(peringkat {int(run['rank'])}). Konteks generasi = lima chunk teratas: "
          + ", ".join(f"`{c}`" for c in run.top[:5]) + ".\n",
          table(["Kolom", "Isi"], [("Pertanyaan", prompt["question"]), ("Jawaban acuan", ref_raw),
                                   ("Jawaban sistem", cand_raw.replace("|", "/"))]),
          "\n## Tokenisasi (BLEU dan ROUGE-L)\n",
          "Kedua teks dinormalisasi, diubah ke huruf kecil, dan dipecah menjadi token kata; tanda baca dan markdown "
          "terbuang, stopword tidak dihapus.\n",
          table(["Teks", "Jumlah token", "Token"], [("Acuan", len(ref), " ".join(ref)),
                                                   ("Sistem", len(cand), " ".join(cand))])]
    out = {"pid": pid, "seed": seed, "qid": QID, "scenario": SCENARIO, "method": METHOD}

    # BLEU
    b = manual_bleu(cand, ref)
    lib = bleu_lib(cand_raw, ref_raw)
    assert abs(b["score"] - lib) < TOL and abs(lib - stored.loc[pid, "bleu"]) < TOL
    md += ["\n## BLEU\n", table(["n", "Jumlah n-gram sistem", "Cocok (clipped)", "n-gram cocok", "Hitungan p_n", "p_n"],
                                b["rows"]),
           f"\nPanjang sistem c = {b['c_len']}, panjang acuan r = {b['r_len']}. Karena c >= r, BP = 1." if b["bp"] == 1
           else f"\nc = {b['c_len']}, r = {b['r_len']}, BP = exp(1 - r/c) = {f4(b['bp'])}.",
           "\nBLEU = BP x exp((1/4) x (" + " + ".join(f"ln {f4(p)}" for p in b["precisions"]) + "))",
           f" = {f4(b['bp'])} x exp((1/4) x ({f4(sum(math.log(p) for p in b['precisions']))})) = **{f4(b['score'])}**",
           f"\nCocok dengan pustaka sacrebleu dan file hasil: {f4(lib)}."]
    out["bleu"] = {"precisions": b["precisions"], "bp": b["bp"], "score": b["score"]}

    # ROUGE-L
    t, seq = lcs_table(cand, ref)
    rl = rouge_lib(cand_raw, ref_raw)
    lcs = t[-1][-1]
    p, r = lcs / len(cand), lcs / len(ref)
    f = 2 * p * r / (p + r)
    assert abs(f - rl["f"]) < TOL and abs(f - stored.loc[pid, "rouge_l"]) < TOL
    rows = [[f"{i}. {cand[i - 1]}"] + t[i][1:] for i in range(1, len(cand) + 1)]
    md += ["\n## ROUGE-L\n", "Tabel LCS (baris = token sistem, kolom = token acuan; sel = panjang LCS sampai posisi itu):\n",
           table(["Token sistem"] + ref, rows),
           f"\nLCS = {lcs} (urutan: {' '.join(seq)}).",
           f"\nP_lcs = LCS / panjang sistem = {lcs}/{len(cand)} = {f4(p)}; R_lcs = LCS / panjang acuan = {lcs}/{len(ref)} "
           f"= {f4(r)}.",
           f"\nF_lcs (beta = 1) = 2 x P x R / (P + R) = 2 x {f4(p)} x {f4(r)} / ({f4(p)} + {f4(r)}) = **{f4(f)}**"]
    out["rouge_l"] = {"lcs": lcs, "lcs_seq": seq, "p": p, "r": r, "f": f}

    # BERTScore
    sim, h_tok, r_tok, model_type, layer = bertscore_matrix(cand_raw, ref_raw)
    h_in, r_in = range(1, len(h_tok) - 1), range(1, len(r_tok) - 1)  # [CLS]/[SEP] berbobot 0
    best_r = {j: (int(sim[:, j].argmax()), float(sim[:, j].max())) for j in r_in}
    best_h = {i: (int(sim[i, :].argmax()), float(sim[i, :].max())) for i in h_in}
    R = sum(v for _, v in best_r.values()) / len(best_r)
    P = sum(v for _, v in best_h.values()) / len(best_h)
    F = 2 * P * R / (P + R)
    for name, val in (("bertscore_p", P), ("bertscore_r", R), ("bertscore_f1", F)):
        assert abs(val - stored.loc[pid, name]) < 1e-4, (name, val, stored.loc[pid, name])
    md += ["\n## BERTScore\n",
           f"Model {model_type} lapisan {layer}, tanpa idf dan tanpa rescale. Teks tidak ditokenisasi ulang; tokenizer "
           f"WordPiece memecahnya menjadi {len(h_tok) - 2} token sistem dan {len(r_tok) - 2} token acuan (di luar [CLS] "
           "dan [SEP], yang tetap ikut dalam pencarian maksimum tetapi berbobot 0). Vektor setiap token dinormalisasi "
           "sehingga kemiripan kosinus = hasil kali titik. Vektor 768 dimensi tidak ditampilkan karena dihasilkan model.\n",
           "Recall: setiap token acuan dicocokkan dengan token sistem paling mirip.\n",
           table(["Token acuan", "Token sistem paling mirip", "Kemiripan"],
                 [(r_tok[j], h_tok[i], f4(v)) for j, (i, v) in best_r.items()]),
           f"\nR_BERT = ({' + '.join(f4(v) for _, v in best_r.values())}) / {len(best_r)} = **{f4(R)}**\n",
           "Presisi: setiap token sistem dicocokkan dengan token acuan paling mirip.\n",
           table(["No", "Token sistem", "Token acuan paling mirip", "Kemiripan"],
                 [(k, h_tok[i], r_tok[j], f4(v)) for k, (i, (j, v)) in enumerate(best_h.items(), 1)]),
           f"\nP_BERT = jumlah {f4(sum(v for _, v in best_h.values()))} / {len(best_h)} = **{f4(P)}**",
           f"\nF_BERT = 2 x {f4(P)} x {f4(R)} / ({f4(P)} + {f4(R)}) = **{f4(F)}** (file hasil: "
           f"{f4(stored.loc[pid, 'bertscore_f1'])})."]
    out["bertscore"] = {"model": model_type, "layer": layer, "p": P, "r": R, "f1": F,
                        "recall_matches": [(r_tok[j], h_tok[i], v) for j, (i, v) in best_r.items()],
                        "precision_matches": [(h_tok[i], r_tok[j], v) for i, (j, v) in best_h.items()]}

    # Faithfulness
    fr = faith[pid]
    assert cand_raw.strip() != abstain_only, "contoh harus bukan jawaban abstain murni"
    n_sup = sum(1 if v["verdict"] else 0 for v in fr["verdicts"])
    score = n_sup / len(fr["verdicts"])
    assert abs(score - fr["faithfulness"]) < TOL
    zeros = [v for v in fr["verdicts"] if not v["verdict"]]
    md += ["\n## Faithfulness\n",
           "Langkah 1 dan 2 dikerjakan juri LLM (Claude Haiku 5.5, prompt RAGAS 0.4.3): jawaban dipecah menjadi "
           f"{len(fr['statements'])} pernyataan, lalu setiap pernyataan diberi vonis 1 (didukung lima chunk konteks) "
           "atau 0. Pernyataan dikutip apa adanya dari keluaran juri.\n",
           table(["No", "Pernyataan", "Vonis"],
                 [(k, v["statement"].replace("|", "/"), v["verdict"]) for k, v in enumerate(fr["verdicts"], 1)]),
           f"\nFaithfulness = pernyataan didukung / seluruh pernyataan = {n_sup}/{len(fr['verdicts'])} = "
           f"**{f4(score)}** (file hasil: {f4(fr['faithfulness'])}).\n"]
    if zeros:
        md += ["Alasan juri untuk pernyataan bervonis 0 (dikutip apa adanya):\n"]
        md += ["> " + v["reason"] + "\n" for v in zeros]
    out["faithfulness"] = {"judge": "claude-haiku-5-5", "n_statements": len(fr["verdicts"]), "n_supported": n_sup,
                           "score": score, "verdicts": fr["verdicts"]}

    # Rekap ketiga metode pada unit yang sama
    rows = []
    for meth in ("Baseline", "RM3", "LSA-QE"):
        q = unit.loc[unit.method == meth, "pid"].item()
        rk = int(runs[(runs.seed == seed) & (runs.scenario == SCENARIO) & (runs.qid == QID) & (runs.method == meth)]
                 ["rank"].iloc[0])
        fa = "- (abstain murni)" if answers[q].strip() == abstain_only else f4(faith[q]["faithfulness"])
        rows.append((meth, rk, fa, f4(stored.loc[q, "bertscore_f1"]),
                     f4(stored.loc[q, "bleu"]), f4(stored.loc[q, "rouge_l"])))
    md += ["\n## Rekapitulasi ketiga metode pada unit yang sama\n",
           table(["Metode", "Peringkat chunk acuan", "Faithfulness", "BERTScore F1", "BLEU", "ROUGE-L"], rows)]
    out["recap"] = rows

    (config.RESULTS_DIR / "15_manual_answer_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (config.RESULTS_DIR / "15_manual_answer_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"pid {pid}: BLEU {b['score']:.6f}, ROUGE-L {f:.6f}, BERTScore F1 {F:.6f}, Faithfulness {score:.6f}; "
          "semua cocok dengan file hasil")


if __name__ == "__main__":
    main()
