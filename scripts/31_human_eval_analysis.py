"""Analisis penilaian ahli gizi berpasangan (keputusan 2026-12-02 dan 2026-12-16 di reports/DECISIONS.md). Eksploratif.

P1 = ahli pertama (project 30), P2 = ahli kedua (project 31) di Label Studio. Selisih selalu LSA-QE dikurangi pembanding.

Masukan : results/31_human_eval_project{30,31}.json (ekspor Label Studio), results/26_human_eval_pairs_{tasks.json,key.csv},
          results/09_answer_scores_local.csv, results/23_dense_answer_scores.csv,
          results/generation/{answers,dense_answers}.jsonl dan berkas Faithfulness yang dibaca scripts/10_eval_answers.py
Keluaran: results/31_human_eval_ratings.csv (80 jawaban), results/31_human_eval_analysis.json,
          results/31_human_eval_analysis.md (tabel ringkasan dan tabel lampiran per soal)
"""
import importlib.util
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from qe_lsa import config
from qe_lsa.evaluate import holm, wilcoxon_test

R = config.RESULTS_DIR
RATERS = {"P1": "31_human_eval_project30.json", "P2": "31_human_eval_project31.json"}
PAIRS = ("LSA-QE vs Baseline", "LSA-QE vs Dense")
CRITERIA = ("kebenaran", "kelengkapan")
METRICS = ("bertscore_f1", "bleu", "rouge_l", "faithfulness")
UNSAFE = "Berpotensi menyesatkan"
PREF = {"A lebih baik": "A", "B lebih baik": "B", "Sama": "Sama"}
EARLY = [f"S{i:02d}" for i in range(1, 6)]   # P1 memakai akun lain pada soal ini (orang yang sama)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_export(path, uploaded):
    """Satu baris per jawaban dan satu baris per soal; berhenti bila ekspor tidak lengkap atau teksnya berbeda."""
    tasks = json.loads(path.read_text(encoding="utf-8"))
    assert {t["data"]["item_id"]: t["data"] for t in tasks} == uploaded and len(tasks) == len(uploaded)
    answers, prefs = [], []
    for t in tasks:
        (ann,) = t["annotations"]
        assert not ann["was_cancelled"]
        val = {}
        for r in ann["result"]:
            v = r["value"]
            assert r["from_name"] not in val
            val[r["from_name"]] = " ".join(v["text"]) if "text" in v else v["choices"][0]
        item = t["data"]["item_id"]
        for lab in "AB":
            s = lab.lower()
            answers.append({"item_id": item, "label": lab, "kebenaran": int(val[f"kebenaran_{s}"]),
                            "kelengkapan": int(val[f"kelengkapan_{s}"]), "keamanan": val[f"keamanan_{s}"],
                            "catatan": val.get(f"catatan_{s}", "")})
        prefs.append({"item_id": item, "pref": PREF[val["preferensi"]], "akun": ann["completed_by"]})
    return pd.DataFrame(answers), pd.DataFrame(prefs)


def krippendorff(a, b, levels, ordinal=True):
    """Alpha untuk dua penilai tanpa data hilang (Krippendorff, 2011)."""
    idx = {v: i for i, v in enumerate(levels)}
    o = np.zeros((len(levels), len(levels)))
    for x, y in zip(a, b, strict=True):
        o[idx[x], idx[y]] += 1
        o[idx[y], idx[x]] += 1
    n_c, n = o.sum(axis=1), o.sum()
    d = np.zeros_like(o)
    for c in range(len(levels)):
        for k in range(c + 1, len(levels)):
            d[c, k] = d[k, c] = (n_c[c:k + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2 if ordinal else 1.0
    expected = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return None if expected == 0 else float(1 - (o * d).sum() / expected)


def lsa_sign(pref, lsa_label):
    return 0 if pref == "Sama" else (1 if pref == lsa_label else -1)


def compare(df, items, pair):
    """Selisih skor dan preferensi pada satu pasangan; kunci p belum dikoreksi."""
    sub, it = df[df.pair == pair], items[items.pair == pair]
    other = pair.split(" vs ")[1]
    out = {"n_items": int(len(it)), "scores": {}, "preference": {}}
    for crit in CRITERIA:
        for src in ("rata", "P1", "P2"):
            w = sub.pivot(index="item_id", columns="method", values=f"{crit}_{src}")
            d = (w["LSA-QE"] - w[other]).to_numpy(float)
            out["scores"][f"{crit}_{src}"] = {
                "mean_lsa": float(w["LSA-QE"].mean()), "mean_other": float(w[other].mean()), "diff": float(d.mean()),
                "n_lsa_higher": int((d > 0).sum()), "n_equal": int((d == 0).sum()), "n_lsa_lower": int((d < 0).sum()),
                **wilcoxon_test(d)}
    for src in ("gabungan", "P1", "P2"):
        s = it[f"pref_{src}"]
        win, lose = int((s > 0).sum()), int((s < 0).sum())
        out["preference"][src] = {"lsa": win, "sama": int((s == 0).sum()), "pembanding": lose,
                                  "prop_lsa": win / (win + lose) if win + lose else None,
                                  "p": float(binomtest(win, win + lose).pvalue) if win + lose else 1.0}
    out["unsafe"] = {m: {"n": int(len(g)), "P1": int(g.unsafe_P1.sum()), "P2": int(g.unsafe_P2.sum()),
                         "minimal_satu": int((g.unsafe_P1 | g.unsafe_P2).sum()),
                         "keduanya": int((g.unsafe_P1 & g.unsafe_P2).sum())}
                     for m, g in sub.groupby("method")}
    return out


def analyse(df, items):
    res = {p: compare(df, items, p) for p in PAIRS}
    for group, keys in (("scores", [f"{c}_{s}" for c in CRITERIA for s in ("rata", "P1", "P2")]),
                        ("preference", ["gabungan", "P1", "P2"])):
        for k in keys:
            for p, adj in zip(PAIRS, holm([res[p][group][k]["p"] for p in PAIRS]), strict=True):
                res[p][group][k]["p_holm"] = adj
    return res


def agreement(df, items):
    out = {}
    for name, a, b, levels, ordinal in (
            *((c, df[f"{c}_P1"], df[f"{c}_P2"], [1, 2, 3, 4, 5], True) for c in CRITERIA),
            ("keamanan", df.unsafe_P1, df.unsafe_P2, [False, True], False),
            ("preferensi", items.label_P1, items.label_P2, ["A", "Sama", "B"], True)):
        out[name] = {"n": int(len(a)), "alpha": krippendorff(a, b, levels, ordinal),
                     "level": "ordinal" if ordinal else "nominal", "sama_persis": float((a == b).mean())}
        if name in CRITERIA:
            out[name].update(mean_P1=float(a.mean()), mean_P2=float(b.mean()),
                             selisih_maks_1=float(((a - b).abs() <= 1).mean()))
    return out


def correlations(df):
    out = {}
    for crit in CRITERIA:
        for m in METRICS:
            ok = df[m].notna()
            r = spearmanr(df.loc[ok, f"{crit}_rata"], df.loc[ok, m])
            out[f"{crit}~{m}"] = {"n": int(ok.sum()), "rho": float(r.statistic), "p": float(r.pvalue)}
    return out


def load():
    uploaded = {t["data"]["item_id"]: t["data"]
                for t in json.loads((R / "26_human_eval_pairs_tasks.json").read_text(encoding="utf-8"))}
    df = pd.read_csv(R / "26_human_eval_pairs_key.csv", dtype={"pid": str})
    items = df[df.method == "LSA-QE"][["item_id", "pair", "scenario", "qtype", "label"]].rename(
        columns={"label": "lsa_label"}).reset_index(drop=True)
    for r, f in RATERS.items():
        ans, pref = read_export(R / f, uploaded)
        ans[f"unsafe_{r}"] = ans.pop("keamanan") == UNSAFE
        df = df.merge(ans.rename(columns={c: f"{c}_{r}" for c in (*CRITERIA, "catatan")}),
                      on=["item_id", "label"], validate="one_to_one")
        items = items.merge(pref.rename(columns={"pref": f"label_{r}", "akun": f"akun_{r}"}), on="item_id",
                            validate="one_to_one")
        items[f"pref_{r}"] = [lsa_sign(p, l) for p, l in zip(items[f"label_{r}"], items.lsa_label)]
    items["pref_gabungan"] = np.sign(items.pref_P1 + items.pref_P2)
    for c in CRITERIA:
        df[f"{c}_rata"] = (df[f"{c}_P1"] + df[f"{c}_P2"]) / 2

    scores = pd.concat([pd.read_csv(R / f, dtype={"pid": str})
                        for f in ("09_answer_scores_local.csv", "23_dense_answer_scores.csv")], ignore_index=True)
    gen = pd.concat([pd.read_json(R / "generation" / f, lines=True, dtype={"pid": str})
                     for f in ("answers.jsonl", "dense_answers.jsonl")], ignore_index=True)
    df = df.merge(scores[["pid", "bertscore_f1", "bleu", "rouge_l"]], on="pid", how="left", validate="many_to_one")
    df = _script("10_eval_answers").add_faithfulness(df, gen)
    assert len(df) == 80 and len(items) == 40 and df[["bertscore_f1", "bleu", "rouge_l"]].notna().all().all()
    assert items.groupby("pair").size().to_dict() == {p: 20 for p in PAIRS}
    return df, items


def num(x, d=2, sign=False):
    return "-" if x is None else f"{x:{'+' if sign else ''}.{d}f}".replace(".", ",").replace("-", "−")


def markdown(out, df, items):
    L = ["# Hasil penilaian ahli gizi (eksploratif)", "",
         "Dibuat oleh `scripts/31_human_eval_analysis.py`. P1 = ahli pertama (project 30), P2 = ahli kedua (project 31). "
         "Selisih = LSA-QE dikurangi pembanding.", ""]
    for title, res in (("Seluruh 40 soal", out["utama"]), ("Sensitivitas: tanpa S01–S05", out["tanpa_S01_S05"])):
        L += [f"## {title}", "", "### Kebenaran dan Kelengkapan", "",
              "| Pasangan | Kriteria | Penilai | LSA-QE | Pembanding | Selisih | Lebih tinggi/sama/lebih rendah | p | p Holm |",
              "|---|---|---|---|---|---|---|---|---|"]
        for p in PAIRS:
            for k, s in res[p]["scores"].items():
                crit, src = k.split("_")
                L.append(f"| {p} | {crit.capitalize()} | {src} | {num(s['mean_lsa'], 3)} | {num(s['mean_other'], 3)} | "
                         f"{num(s['diff'], 3, sign=True)} | {s['n_lsa_higher']}/{s['n_equal']}/{s['n_lsa_lower']} | "
                         f"{num(s['p'], 4)} | {num(s['p_holm'], 4)} |")
        L += ["", "### Preferensi", "", "| Pasangan | Penilai | LSA-QE | Sama | Pembanding | Proporsi LSA-QE | p | p Holm |",
              "|---|---|---|---|---|---|---|---|"]
        for p in PAIRS:
            for k, s in res[p]["preference"].items():
                L.append(f"| {p} | {k} | {s['lsa']} | {s['sama']} | {s['pembanding']} | {num(s['prop_lsa'])} | "
                         f"{num(s['p'], 4)} | {num(s['p_holm'], 4)} |")
        L += ["", f"### Jawaban \"{UNSAFE}\"", "", "| Pasangan | Metode | Jawaban | P1 | P2 | Minimal satu | Keduanya |",
              "|---|---|---|---|---|---|---|"]
        for p in PAIRS:
            for m, u in res[p]["unsafe"].items():
                L.append(f"| {p} | {m} | {u['n']} | {u['P1']} | {u['P2']} | {u['minimal_satu']} | {u['keduanya']} |")
        L.append("")
    L += ["## Kesepakatan antarpenilai", "", "| Penilaian | n | Krippendorff's alpha | Sama persis |", "|---|---|---|---|"]
    for k, a in out["kesepakatan"].items():
        L.append(f"| {k.capitalize()} ({a['level']}) | {a['n']} | {num(a['alpha'], 3)} | {num(100 * a['sama_persis'], 1)}% |")
    L += ["", "## Korelasi Spearman dengan metrik otomatis (rata-rata P1 dan P2)", "",
          "Dua jawaban berasal dari soal yang sama sehingga nilai p hanya perkiraan.", "",
          "| Kriteria | Metrik | n | rho | p |", "|---|---|---|---|---|"]
    for k, c in out["korelasi"].items():
        crit, m = k.split("~")
        L.append(f"| {crit.capitalize()} | {m} | {c['n']} | {num(c['rho'], 3)} | {'< 0,0001' if c['p'] < 1e-4 else num(c['p'], 4)} |")
    L += ["", "## Tabel lampiran: penilaian per soal", "",
          "Nilai ditulis Kebenaran/Kelengkapan; tanda * = ditandai \"Berpotensi menyesatkan\".", "",
          "| Soal | Tipe | Skenario | Pembanding | LSA-QE P1 | LSA-QE P2 | Pembanding P1 | Pembanding P2 | Preferensi P1 | Preferensi P2 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    cell = {(r.item_id, r.method): {q: f"{getattr(r, f'kebenaran_{q}')}/{getattr(r, f'kelengkapan_{q}')}"
                                       f"{'*' if getattr(r, f'unsafe_{q}') else ''}" for q in RATERS}
            for r in df.itertuples()}
    for r in items.itertuples():
        o = r.pair.split(" vs ")[1]
        a, b, name = cell[(r.item_id, "LSA-QE")], cell[(r.item_id, o)], {1: "LSA-QE", 0: "Sama", -1: o}
        L.append(f"| {r.item_id} | {r.qtype} | {r.scenario} | {o} | {a['P1']} | {a['P2']} | {b['P1']} | {b['P2']} | "
                 f"{name[r.pref_P1]} | {name[r.pref_P2]} |")
    return "\n".join(L) + "\n"


def main():
    df, items = load()
    late = ~df.item_id.isin(EARLY), ~items.item_id.isin(EARLY)
    out = {"akun": {r: {str(k): int(v) for k, v in items[f"akun_{r}"].value_counts().sort_index().items()} for r in RATERS},
           "utama": analyse(df, items), "tanpa_S01_S05": analyse(df[late[0]], items[late[1]]),
           "kesepakatan": agreement(df, items), "kesepakatan_tanpa_S01_S05": agreement(df[late[0]], items[late[1]]),
           "korelasi": correlations(df)}
    cols = ["item_id", "label", "method", "pair", "scenario", "qtype", "pid",
            *(f"{c}_{r}" for r in RATERS for c in (*CRITERIA, "unsafe", "catatan"))]
    df[cols].to_csv(R / "31_human_eval_ratings.csv", index=False, encoding="utf-8", lineterminator="\n")
    (R / "31_human_eval_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    md = markdown(out, df, items)
    (R / "31_human_eval_analysis.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()
