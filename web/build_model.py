"""Model query e5-base untuk browser: vocab dipangkas ke token korpus, mean pooling + normalisasi di dalam graf,
lalu tabel embedding int8 (Gather) dan bobot MatMul 8-bit (MatMulNBits, blok 32; komputasi tetap fp32).
Juga menghitung embedding chunk yang belum ada (model asli, fp32).

Dijalankan dengan Python yang punya torch, transformers, onnxruntime, onnx, onnx_ir:
  python web/build_model.py <texts.json> <qemb.npz> <missing.json> <outdir>
Keluaran di <outdir>: model.onnx, vocab_map.json (id asli -> id baru), tokenizer.json, tokenizer_config.json,
missing_emb.npz, parity.json
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import AutoModel, AutoTokenizer

NAME, REV = "intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a"


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, input_ids, attention_mask):
        h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(v, dim=-1)


def main(texts_path, qemb_path, missing_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV, local_files_only=True)
    model = AutoModel.from_pretrained(NAME, revision=REV, local_files_only=True).eval()

    # embedding chunk yang belum ada: model asli fp32, prefiks passage
    missing = json.loads(Path(missing_path).read_text(encoding="utf-8"))
    enc = Encoder(model)
    vecs = []
    with torch.no_grad():
        for i in range(0, len(missing), 16):
            b = tok(["passage: " + t for _, t in missing[i:i + 16]], padding=True, truncation=True,
                    max_length=512, return_tensors="pt")
            vecs.append(enc(b["input_ids"], b["attention_mask"]).numpy())
    np.savez(out / "missing_emb.npz", cids=np.array([c for c, _ in missing]),
             vecs=np.concatenate(vecs).astype(np.float32) if vecs else np.zeros((0, 768), np.float32))

    # vocab yang dipertahankan: token korpus, pertanyaan, jawaban, parafrasa, dan token khusus
    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    keep = set(tok.all_special_ids) | set(range(4))
    for i in range(0, len(texts), 256):
        for ids in tok(["query: " + t for t in texts[i:i + 256]], truncation=False)["input_ids"]:
            keep.update(ids)
    keep = sorted(keep)
    old2new = {o: n for n, o in enumerate(keep)}
    emb = model.get_input_embeddings().weight.data
    new = torch.nn.Embedding(len(keep), emb.shape[1])
    new.weight.data = emb[keep].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(keep)
    print(f"vocab {emb.shape[0]} -> {len(keep)}")

    f32 = out / "model_f32.onnx"
    dummy = tok(["query: contoh"], return_tensors="pt")
    ids = torch.tensor([[old2new[i] for i in dummy["input_ids"][0].tolist()]])
    torch.onnx.export(Encoder(model), (ids, dummy["attention_mask"]), str(f32), dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=["embedding"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                    "embedding": {0: "b"}}, opset_version=14)
    q8 = out / "model.onnx"
    g8 = out / "model_g8.onnx"
    quantize_dynamic(str(f32), str(g8), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    q = MatMulNBitsQuantizer(onnx.load(str(g8)), bits=8, block_size=32, is_symmetric=True)
    q.process()
    onnx.save(q.model.model, str(q8))
    g8.unlink()
    f32.unlink()
    for p in out.glob("model_f32.onnx*"):
        p.unlink()

    # paritas: embedding query dari model browser vs embedding tersimpan (model asli)
    z = np.load(qemb_path)
    sess = ort.InferenceSession(str(q8), providers=["CPUExecutionProvider"])
    cos, unk = [], 0
    for text, ref in zip(z["texts"].tolist(), z["vecs"]):
        t = tok(["query: " + text])
        mapped = [old2new.get(i, tok.unk_token_id) for i in t["input_ids"][0]]
        unk += sum(i not in old2new for i in t["input_ids"][0])
        v = sess.run(None, {"input_ids": np.array([mapped], dtype=np.int64),
                            "attention_mask": np.array([t["attention_mask"][0]], dtype=np.int64)})[0][0]
        cos.append(float(v @ ref))
    par = {"n_queries": len(cos), "cos_min": min(cos), "cos_mean": float(np.mean(cos)), "unk_tokens": unk,
           "vocab_kept": len(keep), "model_bytes": q8.stat().st_size}
    (out / "parity.json").write_text(json.dumps(par, indent=1), encoding="utf-8")
    print(par)

    (out / "vocab_map.json").write_text(json.dumps(keep), encoding="utf-8")
    snap = Path(tok.name_or_path) if Path(tok.name_or_path).exists() else None
    if snap is None:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(NAME, revision=REV, local_files_only=True))
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(snap / f, out / f)


if __name__ == "__main__":
    main(*sys.argv[1:5])
