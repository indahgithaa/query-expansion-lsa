"""Faithfulness jawaban Dense dengan juri dan notebook yang sama (keputusan 2026-12-03 di reports/DECISIONS.md).

Pemakaian:
  python scripts/27_dense_faithfulness.py prepare   masukan, dataset, dan kernel Kaggle
  python scripts/27_dense_faithfulness.py merge     gabungkan kaggle/dense_faith/out_v*/faithfulness.jsonl

prepare: satu baris per pid Dense baru (results/generation/dense_answers.jsonl) dengan pertanyaan, jawaban, dan lima
chunk konteks, disusun persis seperti build_inputs di scripts/08_kaggle_faithfulness.py. Sebagai pemeriksaan, pid
Dense yang dipakai ulang dari generasi utama disusun dengan fungsi yang sama dan harus identik dengan baris
kaggle/faith/input/faith_inputs.jsonl. Notebook = notebook skrip 08 mode "full" tanpa perubahan.

merge: per pid diambil catatan tanpa galat terakhir (bila tidak ada, catatan galat terakhir). Hasil kumulatif ditulis
ke kaggle/dense_faith/input/faithfulness.jsonl untuk sesi berikutnya. Bila semua pid sudah dinilai dan setiap pid
bergalat sudah dicoba ulang sekali, hasil final ditulis ke results/generation/dense_faithfulness.jsonl.
"""
import importlib.util
import json
import re
import sys

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.generation import build_prompt, prompt_id

USER = "indahgithaa"
DATASET = "qe-lsa-dense-faith-inputs"
KERNEL = "qe-lsa-dense-faithfulness"
ROOT = config.ROOT / "kaggle" / "dense_faith"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jsonl(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def build_inputs(runs_path, answers: dict) -> dict:
    """Sama dengan build_inputs skrip 08, untuk berkas run dan kumpulan jawaban yang diberikan."""
    corpus = load_corpus()
    text_of = {c.cid: c.text for cs in corpus.chunks.values() for c in cs}
    seen = {}
    for r in jsonl(runs_path):
        ctx = [text_of[c].strip() for c in r["top"][:config.GEN_TOP_CHUNKS]]
        pid = prompt_id(build_prompt(r["question"], [text_of[c] for c in r["top"][:config.GEN_TOP_CHUNKS]]))
        if pid in answers:
            seen.setdefault(pid, {"pid": pid, "question": r["question"].strip(), "answer": answers[pid],
                                  "contexts": ctx})
    return seen


def prepare():
    G = config.RESULTS_DIR / "generation"
    runs = config.RESULTS_DIR / "20_dense_test_runs.jsonl"
    new = {r["pid"]: r["answer"] for r in jsonl(G / "dense_answers.jsonl")}
    items = build_inputs(runs, new)
    assert set(items) == set(new), "pid masukan tidak cocok dengan dense_answers.jsonl"

    old_ans = {r["pid"]: r["answer"] for r in jsonl(G / "answers.jsonl")}
    reused = build_inputs(runs, old_ans)
    old_rows = {r["pid"]: r for r in jsonl(config.ROOT / "kaggle" / "faith" / "input" / "faith_inputs.jsonl")}
    assert reused and all(reused[p] == old_rows[p] for p in reused), "penyusunan masukan berbeda dengan skrip 08"

    (ROOT / "input").mkdir(parents=True, exist_ok=True)
    (ROOT / "kernel").mkdir(parents=True, exist_ok=True)
    with (ROOT / "input" / "faith_inputs.jsonl").open("w", encoding="utf-8") as f:
        for p in sorted(items):
            f.write(json.dumps(items[p], ensure_ascii=False) + "\n")
    (ROOT / "input" / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    nb = _script("08_kaggle_faithfulness").notebook("full")
    (ROOT / "kernel" / "faithfulness_ragas.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False),
                                                              encoding="utf-8")
    (ROOT / "kernel" / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{KERNEL}", "title": KERNEL, "code_file": "faithfulness_ragas.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{USER}/{DATASET}"], "kernel_sources": [], "competition_sources": []}, indent=2),
        encoding="utf-8")
    print(f"masukan: {len(items)} pid baru; pemeriksaan {len(reused)} pid dipakai ulang identik dengan skrip 08")


def merge():
    outs = sorted(ROOT.glob("out_v*/faithfulness.jsonl"), key=lambda p: int(re.search(r"out_v(\d+)", str(p))[1]))
    pids = {r["pid"] for r in jsonl(ROOT / "input" / "faith_inputs.jsonl")}
    best, attempts = {}, {}
    for path in outs:
        for r in jsonl(path):
            attempts[r["pid"]] = attempts.get(r["pid"], 0) + 1
            if r["error"] is None or best.get(r["pid"], {}).get("error") is not None or r["pid"] not in best:
                best[r["pid"]] = r
    assert set(best) <= pids
    rows = [best[p] for p in sorted(best)]
    with (ROOT / "input" / "faithfulness.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = [r["pid"] for r in rows if r["error"] is not None]
    retry = [p for p in errors if attempts[p] < 2]
    vals = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    print(f"sesi: {[p.parent.name for p in outs]}; dinilai {len(rows)}/{len(pids)}, bernilai {len(vals)}, "
          f"galat {len(errors)} (perlu dicoba ulang {len(retry)}), rata-rata sementara "
          f"{sum(vals) / max(len(vals), 1):.4f}")
    if len(rows) == len(pids) and not retry:
        final = config.RESULTS_DIR / "generation" / "dense_faithfulness.jsonl"
        with final.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"final: {final} (galat tetap kosong: {errors})")


if __name__ == "__main__":
    {"prepare": prepare, "merge": merge}[sys.argv[1]]()
