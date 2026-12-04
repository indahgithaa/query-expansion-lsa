"""Masukan Kaggle untuk embedding Dense (keputusan 2026-12-02 di reports/DECISIONS.md).

Pemakaian: python scripts/17_dense_kaggle_inputs.py dev|test
- dev : ketiga kandidat; chunk laporan validasi seed 1–3; pertanyaan TPL + parafrasa validasi.
- test: hanya model di config/locked_dense.json; chunk laporan uji seed 1–10 yang belum di-embed pada tahap dev;
        parafrasa uji. Tahap ini menolak berjalan sebelum konfigurasi Dense dikunci.

Keluaran: kaggle/dense/input/dense_{tahap}.json (tidak masuk git; berisi teks laporan),
          kaggle/dense/input/dataset-metadata.json, kaggle/dense/kernel/dense_embed.ipynb + kernel-metadata.json
"""
import json
import sys

from qe_lsa import config, dense
from qe_lsa.data import load_corpus
from qe_lsa.split import load_paraphrases, split_documents

ROOT = config.ROOT / "kaggle" / "dense"
DATASET = "indahgithaa/qe-lsa-dense-inputs"
KERNEL = "indahgithaa/qe-lsa-dense-embed"

NOTEBOOK_CODE = r'''
import hashlib, json, os, platform, time
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np, torch
from importlib.metadata import version
from sentence_transformers import SentenceTransformer
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)

src = [p for p in __import__("glob").glob(f"/kaggle/input/**/dense_{PHASE}.json", recursive=True)]
assert len(src) == 1, src
data = json.load(open(src[0], encoding="utf-8"))
assert data["phase"] == PHASE
env = {k: version(k) for k in ("torch", "transformers", "sentence-transformers", "tokenizers", "huggingface_hub")}
env |= {"python": platform.python_version(), "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
print(json.dumps(env, indent=2))
cids = [c for c, _ in data["passages"]]
texts = [t for _, t in data["passages"]]
print(PHASE, len(cids), "chunk,", len(data["queries"]), "pertanyaan, model:", list(data["models"]))

for key, spec in data["models"].items():
    t0 = time.time()
    torch.manual_seed(0)
    model = SentenceTransformer(spec["name"], revision=spec["revision"], device="cuda:0")
    model.eval()
    def enc(xs):
        v = model.encode(xs, batch_size=data["batch_size"], convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)
    p_in = [spec["passage_prefix"] + t for t in texts]
    q_in = [spec["query_prefix"] + q for q in data["queries"]]
    pv, qv = enc(p_in), enc(q_in)
    lens = [len(x) for x in model.tokenizer(p_in, add_special_tokens=True, truncation=False)["input_ids"]]
    np.savez(f"/kaggle/working/{key}_{PHASE}.npz", passage_cids=np.array(cids), passage_vecs=pv,
             query_texts=np.array(data["queries"]), query_vecs=qv)
    meta = {**spec, "phase": PHASE, "batch_size": data["batch_size"], "dtype": "float32", "device": "cuda:0",
            "max_seq_length": int(model.max_seq_length), "dim": int(pv.shape[1]),
            "n_passages": len(cids), "n_queries": len(q_in),
            "n_truncated": int(sum(n > model.max_seq_length for n in lens)), "max_tokens": int(max(lens)),
            "modules": str(model), "prompts": getattr(model, "prompts", None),
            "default_prompt_name": getattr(model, "default_prompt_name", None),
            "sha256_passage_vecs": hashlib.sha256(pv.tobytes()).hexdigest(),
            "sha256_query_vecs": hashlib.sha256(qv.tobytes()).hexdigest(),
            "seconds": round(time.time() - t0, 1), "environment": env}
    json.dump(meta, open(f"/kaggle/working/{key}_{PHASE}.json", "w"), indent=2)
    print(key, {k: meta[k] for k in ("dim", "max_seq_length", "n_truncated", "max_tokens", "seconds")}, flush=True)
    del model
    torch.cuda.empty_cache()
'''


def notebook(phase: str) -> dict:
    cells = [
        ("markdown", "# Embedding pembanding Dense\nEncoder multibahasa (bukan LLM generatif), revisi dipin, float32, "
                     "vektor dinormalisasi. Keluaran per model: `{model}_{tahap}.npz` dan `.json`."),
        ("code", f'PHASE = "{phase}"'),
        ("code", "!pip install -q sentence-transformers==5.7.0 transformers==5.17.0 tokenizers==0.23.2 2>&1 | tail -2"),
        ("code", NOTEBOOK_CODE.strip()),
    ]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    phase = sys.argv[1]
    assert phase in ("dev", "test")
    corpus = load_corpus()
    para = load_paraphrases()
    dev_docs = sorted({d for s in config.TUNING_SEEDS for d in split_documents(corpus, s)["dev"]})
    dev_queries = sorted({qa.question for qa in corpus.qas} | {p for ps in para["dev"].values() for p in ps})
    if phase == "dev":
        models = dict(dense.CANDIDATES)
        docs, queries = dev_docs, dev_queries
    else:
        lock = json.loads((config.ROOT / "config" / "locked_dense.json").read_text(encoding="utf-8"))
        models = {lock["model_key"]: dense.CANDIDATES[lock["model_key"]]}
        test_docs = {d for s in config.SEEDS for d in split_documents(corpus, s)["test"]}
        docs = sorted(test_docs - set(dev_docs))
        queries = sorted({p for ps in para["test"].values() for p in ps} - set(dev_queries))
    passages = sorted(([c.cid, c.text] for d in docs for c in corpus.chunks[d]), key=lambda x: x[0])
    (ROOT / "input").mkdir(parents=True, exist_ok=True)
    (ROOT / "kernel").mkdir(parents=True, exist_ok=True)
    payload = {"phase": phase, "models": models, "batch_size": dense.BATCH_SIZE, "queries": queries,
               "passages": passages}
    (ROOT / "input" / f"dense_{phase}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (ROOT / "input" / "dataset-metadata.json").write_text(json.dumps(
        {"title": "qe-lsa-dense-inputs", "id": DATASET, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    (ROOT / "kernel" / "dense_embed.ipynb").write_text(json.dumps(notebook(phase), indent=1, ensure_ascii=False),
                                                       encoding="utf-8")
    (ROOT / "kernel" / "kernel-metadata.json").write_text(json.dumps(
        {"id": KERNEL, "title": "qe-lsa-dense-embed", "code_file": "dense_embed.ipynb", "language": "python",
         "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
         "dataset_sources": [DATASET], "kernel_sources": [], "competition_sources": []}, indent=2), encoding="utf-8")
    print(f"{phase}: {len(docs)} laporan, {len(passages)} chunk, {len(queries)} pertanyaan, model {list(models)}")


if __name__ == "__main__":
    main()
