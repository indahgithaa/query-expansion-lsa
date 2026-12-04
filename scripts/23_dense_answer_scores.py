"""Skor kualitas jawaban (BLEU, ROUGE-L, BERTScore) untuk prompt Dense yang baru (keputusan 2026-12-02).

Pengaturan sama dengan scripts/09_answer_scores_local.py: BERTScore 0.3.13 lang="id" (bert-base-multilingual-cased
lapisan 9), tanpa idf dan tanpa rescale, batch 16. Sebagai pemeriksaan, 20 pid pertama dari skor utama dihitung
ulang dengan fungsi yang sama dan harus cocok dengan results/09_answer_scores_local.csv.

Masukan : results/generation/dense_answers.jsonl, kaggle/dense_gen/input/prompts.jsonl (jawaban acuan)
Keluaran: results/23_dense_answer_scores.csv, results/23_dense_answer_scores.json
"""
import csv
import json
import time
from importlib.metadata import version

import bert_score
import pandas as pd
import torch

from qe_lsa import config
from qe_lsa.answer_metrics import bleu, rouge_l

N_CHECK = 20


def score(pids, cands, golds):
    rows = []
    for p, c, g in zip(pids, cands, golds):
        rl = rouge_l(c, g)
        rows.append({"pid": p, "bleu": bleu(c, g), "rouge_l": rl["f"], "rouge_l_p": rl["p"], "rouge_l_r": rl["r"]})
    (P, R, F), hash_code = bert_score.score(cands, golds, lang="id", batch_size=16, idf=False,
                                          rescale_with_baseline=False, return_hash=True, verbose=False)
    for row, p, r, f in zip(rows, P.tolist(), R.tolist(), F.tolist()):
        row |= {"bertscore_f1": f, "bertscore_p": p, "bertscore_r": r}
    return rows, hash_code


def jsonl(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def main():
    torch.manual_seed(0)
    answers = {r["pid"]: r["answer"] for r in jsonl(config.RESULTS_DIR / "generation" / "dense_answers.jsonl")}
    refs = {r["pid"]: r["reference"] for r in jsonl(config.ROOT / "kaggle" / "dense_gen" / "input" / "prompts.jsonl")}
    pids = sorted(answers)
    assert set(pids) == set(refs)

    # pemeriksaan kesamaan pengaturan dengan skor utama
    old = pd.read_csv(config.RESULTS_DIR / "09_answer_scores_local.csv", dtype={"pid": str}).set_index("pid")
    old_ans = {r["pid"]: r["answer"] for r in jsonl(config.RESULTS_DIR / "generation" / "answers.jsonl")}
    old_ref = {r["pid"]: r["reference"] for r in jsonl(config.ROOT / "kaggle" / "input" / "prompts.jsonl")}
    chk = sorted(old_ans)[:N_CHECK]
    chk_rows, _ = score(chk, [old_ans[p] for p in chk], [old_ref[p] for p in chk])
    max_diff = max(abs(r[k] - old.loc[r["pid"], k]) for r in chk_rows for k in ("bleu", "rouge_l", "bertscore_f1"))
    assert max_diff < 1e-5, max_diff

    t0 = time.time()
    rows, hash_code = score(pids, [answers[p] for p in pids], [refs[p] for p in pids])
    seconds = time.time() - t0
    tok = bert_score.utils.get_tokenizer(bert_score.utils.lang2model["id"], use_fast=False)
    texts = [answers[p] for p in pids] + [refs[p] for p in pids]
    n_trunc = sum(len(tok.encode(t, add_special_tokens=True)) > tok.model_max_length for t in texts)

    out = config.RESULTS_DIR / "23_dense_answer_scores.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"n_pids": len(rows), "bertscore_hash": hash_code, "bertscore_seconds": round(seconds, 1),
            "n_texts_truncated_512": n_trunc, "check_vs_09": {"n_pids": N_CHECK, "max_abs_diff": max_diff},
            "versions": {k: version(k) for k in ("bert-score", "sacrebleu", "torch", "transformers")}}
    (config.RESULTS_DIR / "23_dense_answer_scores.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
