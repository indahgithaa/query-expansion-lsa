"""Prompt generasi untuk unit Dense dan notebook Kaggle (keputusan 2026-12-02 di reports/DECISIONS.md).

Prompt disusun sama dengan scripts/05_build_prompts.py dari 5 chunk teratas results/20_dense_test_runs.jsonl.
Prompt yang identik dengan prompt di results/generation/answers.jsonl memakai jawaban yang ada; hanya prompt baru
yang dibangkitkan. Notebook = notebook generasi utama (scripts/06_kaggle_prepare.py) dengan revisi model dan
tokenizer dipin ke revisi generasi utama.

Keluaran: results/22_dense_prompt_map.csv, kaggle/dense_gen/input/prompts.jsonl (tidak masuk git),
          kaggle/dense_gen/input/dataset-metadata.json, kaggle/dense_gen/kernel/{generate_qwen.ipynb, kernel-metadata.json}
"""
import csv
import importlib.util
import json

from qe_lsa import config
from qe_lsa.data import load_corpus
from qe_lsa.generation import build_prompt, prompt_id

USER = "indahgithaa"
DATASET = "qe-lsa-dense-prompts"
KERNEL = "qe-lsa-dense-generation"
MODEL_REVISION = "e45c27e8f463817db788d141a73a3c235a0a7c0c"  # results/generation/environment.json


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    env = json.loads((config.RESULTS_DIR / "generation" / "environment.json").read_text(encoding="utf-8"))
    assert env["model_revision"] == MODEL_REVISION
    corpus = load_corpus()
    text_of = {c.cid: c.text for cs in corpus.chunks.values() for c in cs}
    answer_of = {q.qid: q.answer for q in corpus.qas}
    have = {json.loads(l)["pid"] for l in (config.RESULTS_DIR / "generation" / "answers.jsonl").open(encoding="utf-8")}
    new, rows = {}, []
    with (config.RESULTS_DIR / "20_dense_test_runs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            prompt = build_prompt(r["question"], [text_of[c] for c in r["top"][:config.GEN_TOP_CHUNKS]])
            pid = prompt_id(prompt)
            if pid not in have:
                new.setdefault(pid, {"pid": pid, "prompt": prompt, "question": r["question"],
                                     "reference": answer_of[r["qid"]]})
            rows.append({k: r[k] for k in ("seed", "scenario", "qid", "qtype", "method")} | {"pid": pid})
    with (config.RESULTS_DIR / "22_dense_prompt_map.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    root = config.ROOT / "kaggle" / "dense_gen"
    (root / "input").mkdir(parents=True, exist_ok=True)
    (root / "kernel").mkdir(parents=True, exist_ok=True)
    with (root / "input" / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for p in sorted(new.values(), key=lambda p: p["pid"]):
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (root / "input" / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")

    nb = _script("06_kaggle_prepare").notebook("full")
    pinned = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if 'MODEL_ID = "' in src and "MODEL_REVISION" not in src:
            src = src.replace("\nMAX_NEW_TOKENS", f'\nMODEL_REVISION = "{MODEL_REVISION}"   # revisi generasi utama\nMAX_NEW_TOKENS')
            pinned += 1
        if '"model_revision": model_info(MODEL_ID).sha' in src:
            src = src.replace('"model_revision": model_info(MODEL_ID).sha',
                              '"model_revision": model_info(MODEL_ID, revision=MODEL_REVISION).sha')
            pinned += 1
        if "llm = LLM(model=MODEL_ID," in src:
            src = src.replace("llm = LLM(model=MODEL_ID,",
                              "llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,")
            pinned += 1
        cell["source"] = src.splitlines(keepends=True)
    assert pinned == 3, pinned
    (root / "kernel" / "generate_qwen.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (root / "kernel" / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{KERNEL}", "title": KERNEL, "code_file": "generate_qwen.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{USER}/{DATASET}"], "kernel_sources": [], "competition_sources": []}, indent=2),
        encoding="utf-8")
    chars = [len(p["prompt"]) for p in new.values()]
    print(f"unit Dense: {len(rows)}, memakai jawaban yang ada: {sum(r['pid'] in have for r in rows)}, "
          f"prompt unik baru: {len(new)}, rata-rata {sum(chars) / len(chars):.0f} karakter, maks {max(chars)}")


if __name__ == "__main__":
    main()
