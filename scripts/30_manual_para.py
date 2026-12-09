"""Perhitungan manual retrieval pada skenario parafrasa (PARA) untuk satu unit uji (keputusan 2026-12-09 di
reports/DECISIONS.md, komentar draf Bu Tirana #1).

Aturan pemilihan contoh (ditetapkan sebelum hasil unit dilihat): qid 63, seed 2, data uji, unit yang sama dengan
contoh manual kualitas jawaban (scripts/15_manual_answer_metrics.py); ketiga metode retrieval. Skenario TPL pada unit
yang sama dipakai sebagai pembanding, sehingga yang berbeda hanya teks pertanyaan. Peringkat dihitung ulang dengan
jalur yang sama dengan scripts/04_test_retrieval.py lalu dicocokkan dengan results/04_test_runs.jsonl.

Masukan : korpus, config/paraphrases.json, results/04_test_runs.jsonl
Keluaran: results/30_manual_para.md, results/30_manual_para.json
"""
import hashlib
import json
from collections import Counter

import pandas as pd

from qe_lsa import config
from qe_lsa.bm25 import baseline_weights
from qe_lsa.data import load_corpus
from qe_lsa.lsa import lsaqe_weights
from qe_lsa.pipeline import METHODS, prepare_seed, query_weights
from qe_lsa.rm3 import rm3_weights
from qe_lsa.split import load_paraphrases, paraphrase_index, question_text
from qe_lsa.text import remove_stopwords, tokenize

QID, SEED = 63, 2


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def num(x):
    """Format angka Indonesia: titik pemisah ribuan, koma desimal."""
    s = f"{x:,}" if isinstance(x, int) else str(x)
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def short(cid):
    return cid.split(":", 1)[1]


def main():
    corpus = load_corpus()
    ctx = prepare_seed(corpus, SEED, index_parts=("test",))
    qa = next(q for q in corpus.qas if q.qid == QID)
    assert qa.doc_id in ctx.parts["test"], "unit harus berasal dari data uji pada seed ini"
    idx = ctx.indexes[qa.doc_id]
    ref_i = idx.chunk_ids.index(qa.ref_cid)
    runs = pd.read_json(config.RESULTS_DIR / "04_test_runs.jsonl", lines=True)
    runs = runs[(runs.seed == SEED) & (runs.qid == QID)]
    para = load_paraphrases()
    out, md = {"qid": QID, "seed": SEED, "doc_id": qa.doc_id, "ref_cid": qa.ref_cid, "qtype": qa.qtype}, []

    # Pemilihan parafrasa (Subbab 4.5.2)
    digest = hashlib.sha256(f"{SEED}|{QID}".encode("utf-8")).digest()
    head = int.from_bytes(digest[:8], "big")
    i_para = paraphrase_index(SEED, QID)
    assert head % config.N_PARAPHRASES == i_para
    q_text = {"TPL": qa.question, "PARA": question_text(qa, SEED, "test", "PARA", para)}
    for scen, text in q_text.items():
        assert set(runs.loc[runs.scenario == scen, "question"]) == {text}
    md += [f"# Perhitungan manual retrieval skenario PARA (qid {QID}, seed {SEED}, data uji)\n",
           f"Laporan {qa.doc_id}, tipe pertanyaan {qa.qtype}, chunk acuan `{short(qa.ref_cid)}`; "
           f"indeks BM25 laporan ini berisi {idx.n} chunk.\n",
           "## Pemilihan parafrasa\n",
           f"SHA-256(\"{SEED}|{QID}\") = `{digest.hex()}`. Delapan byte pertama `{digest[:8].hex()}` sebagai bilangan "
           f"bulat *big-endian* = {num(head)}; {num(head)} mod {config.N_PARAPHRASES} = **{i_para}**. Karena unit berasal "
           f"dari data uji, kalimat diambil dari daftar parafrasa pengujian tipe {qa.qtype} indeks {i_para} "
           f"(dihitung dari 0).\n",
           table(["Skenario", "Pertanyaan"], [(s, t) for s, t in q_text.items()])]
    out["paraphrase"] = {"sha256": digest.hex(), "first8": digest[:8].hex(), "int": head, "index": i_para,
                         "text": q_text["PARA"]}

    # Preprocessing dan Baseline
    toks = {s: remove_stopwords(tokenize(t)) for s, t in q_text.items()}
    md += ["\n## *Preprocessing* dan Baseline\n",
           "Pertanyaan dinormalisasi, di-*tokenize*, dan stopword dihapus. Bobot Baseline = jumlah kemunculan *term*. "
           "Kolom idf dan BM25 mengacu pada indeks laporan ini; BM25 dihitung pada chunk acuan.\n"]
    out["tokens"] = toks
    for scen in ("TPL", "PARA"):
        w = baseline_weights(toks[scen])
        rows = [(t, int(c), "ya" if t in ctx.lsa.term_index else "tidak",
                 f4(idx.idf[t]) if t in idx.idf else "-", f4(idx.bm25(t, ref_i)), f4(c * idx.bm25(t, ref_i)))
                for t, c in Counter(toks[scen]).items()]
        md += [f"**{scen}**: token {toks[scen]}\n",
               table(["Term", "Bobot", "Di kosakata LSA", "idf", "BM25 chunk acuan", "Bobot x BM25"], rows),
               f"\nSkor Baseline chunk acuan = {f4(sum(c * idx.bm25(t, ref_i) for t, c in w.items()))}\n"]

    # RM3 pada PARA
    w_rm3, dbg = rm3_weights(idx, ctx.nosw, toks["PARA"])
    md += ["\n## RM3 pada pertanyaan PARA\n",
           f"Umpan balik: {config.RM3_FB_DOCS} chunk teratas Baseline, bobot softmax skor Baseline.\n",
           table(["Chunk umpan balik", "Skor Baseline", "alpha"],
                 [(short(c), f4(s), f4(a)) for c, s, a in zip(dbg["fb"], dbg["fb_scores"], dbg["alpha"])]),
           f"\n{config.RM3_FB_TERMS} *term* teratas P(t|R) dinormalisasi ulang, lalu diinterpolasi dengan "
           f"lambda = {num(config.RM3_LAMBDA)}: w_t = lambda x count_q(t)/\\|q\\| + (1 - lambda) x P'(t\\|R).\n",
           table(["Term", "P(t\\|R)", "P'(t\\|R)", "Bobot akhir"],
                 [(t, f4(p), f4(dbg["p_top"][t]), f4(w_rm3[t])) for t, p in dbg["p_r_raw"].items()]),
           "\nBobot *term* pertanyaan yang tidak masuk 20 teratas: "
           + (", ".join(f"{t} = {f4(w_rm3[t])}" for t in sorted(set(toks["PARA"]) - set(dbg["p_top"]))) or "-")]
    out["rm3"] = {"fb": dbg["fb"], "alpha": [float(a) for a in dbg["alpha"]],
                  "terms": {t: w_rm3[t] for t in dbg["p_top"]}}

    # LSA-QE pada PARA
    w_lsa, sel = lsaqe_weights(ctx.lsa, toks["PARA"])
    in_v = [t for t in toks["PARA"] if t in ctx.lsa.term_index]
    scale = config.LSAQE_GAMMA * len(toks["PARA"])
    total = sum(c for _, c in sel)
    md += ["\n## LSA-QE pada pertanyaan PARA\n",
           f"Token yang ada di kosakata LSA ({len(in_v)}): {in_v}. Centroid = rata-rata vektor *term* tersebut; "
           f"{config.LSAQE_N_TERMS} *term* dengan cosine tertinggi (bukan token pertanyaan) dipilih. "
           f"Bobot ekspansi = gamma x \\|q\\| x cos / jumlah cos = {num(config.LSAQE_GAMMA)} x {len(toks['PARA'])} x cos / "
           f"{f4(total)}.\n",
           table(["Term ekspansi", "Cosine", "Bobot", "BM25 chunk acuan"],
                 [(t, f4(c), f4(scale * c / total), f4(idx.bm25(t, ref_i))) for t, c in sel])]
    out["lsaqe"] = {"in_vocab": in_v, "expansion": [(t, c, scale * c / total) for t, c in sel]}

    # Rekap peringkat TPL vs PARA, dicocokkan dengan hasil uji
    rows, out["ranks"] = [], {}
    for meth in METHODS:
        r = {}
        for scen in ("TPL", "PARA"):
            ranked, scores = idx.rank(query_weights(ctx, qa.doc_id, q_text[scen], meth))
            r[scen] = ranked.index(qa.ref_cid) + 1
            stored = runs[(runs.scenario == scen) & (runs.method == meth)]
            assert len(stored) == 1 and int(stored["rank"].iloc[0]) == r[scen], (meth, scen)
            r[f"{scen}_score"] = float(scores[r[scen] - 1])
            r[f"{scen}_n_positive"] = int((scores > 0).sum())
        out["ranks"][meth] = r
        rows.append((meth, r["TPL"], f4(1 / r["TPL"]), r["PARA"], f4(1 / r["PARA"]), f4(r["PARA_score"])))
    md += ["\n## Peringkat chunk acuan: TPL dibandingkan dengan PARA\n",
           table(["Metode", "Peringkat TPL", "RR TPL", "Peringkat PARA", "RR PARA", "Skor chunk acuan (PARA)"], rows),
           "\nSemua peringkat sama dengan `results/04_test_runs.jsonl`."]
    for meth, r in out["ranks"].items():
        for scen in ("TPL", "PARA"):
            if r[f"{scen}_score"] == 0:
                md.append(f"\n{meth} {scen}: skor chunk acuan 0, sedangkan {r[f'{scen}_n_positive']} chunk bernilai "
                          f"positif. Chunk bernilai 0 berurutan menurut pengidentifikasinya (pengurutan stabil), "
                          f"sehingga peringkat {r[scen]} ditentukan oleh urutan pengidentifikasi, bukan oleh skor.")

    (config.RESULTS_DIR / "30_manual_para.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (config.RESULTS_DIR / "30_manual_para.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
