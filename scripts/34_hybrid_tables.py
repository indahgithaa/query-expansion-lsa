"""Tabel Markdown hasil retrieval: Hybrid (LSA-QE+Dense), Dense, dan LSA-QE pada data uji.

Masukan : results/33_hybrid_test.json (fusi, keputusan 2026-12-24), results/21_dense_comparison.json (LSA-QE vs Dense)
Keluaran: results/34_hybrid_tables.md
"""
import json

from qe_lsa import config

R = config.RESULTS_DIR
METHODS = (("LSA-QE+Dense", "Hybrid (LSA-QE+Dense)"), ("Dense", "Dense (embedding)"), ("LSA-QE", "LSA-QE"))
METRICS = (("mrr", "MRR", 1), ("r@1", "Recall@1", 1), ("r@3", "Recall@3", 1), ("r@5", "Recall@5", 1),
           ("r@10", "Recall@10", 1), ("r@20", "Recall@20", 1), ("ndcg10", "NDCG@10", 1),
           ("median_rank", "Median peringkat", -1), ("fail_rate", "Angka kegagalan (peringkat > 10)", -1))
SUBSETS = (("clean_C1", "Subset bersih C1 (hasil utama)"), ("all_units", "Seluruh data uji (pembanding)"))
SCENARIOS = (("overall", "Semua skenario"), ("TPL", "Skenario TPL (pertanyaan template)"),
             ("PARA", "Skenario PARA (pertanyaan parafrasa)"))
TEST_LABEL = {"significance": "MRR", "r@5": "Recall@5", "r@10": "Recall@10", "ndcg10": "NDCG@10"}


def num(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def signed(x: float) -> str:
    return ("+" if x >= 0 else "") + num(x)


def metric_table(block: dict) -> list[str]:
    head = "| Metrik | " + " | ".join(lbl for _, lbl in METHODS) + " |"
    lines = [head, "|---|" + "---|" * len(METHODS)]
    for key, label, direction in METRICS:
        vals = [block[m][key] for m, _ in METHODS]
        best = max(vals) if direction > 0 else min(vals)
        d = 1 if key == "median_rank" else 4
        cells = [f"**{num(v, d)}**" if v == best else num(v, d) for v in vals]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def tests(hyb: dict, den: dict) -> list[str]:
    lines = ["| Metrik | Pasangan | Selisih | CI 95% | Lebih baik/buruk/seri | p Holm | Signifikan |",
             "|---|---|---|---|---|---|---|"]
    rows = []
    for key, label in TEST_LABEL.items():
        hs = hyb["significance"] if key == "significance" else hyb["significance_secondary"][key]
        ds = None
        if key == "significance":
            ds = den["significance"]
        elif key in den.get("significance_secondary", {}):
            ds = den["significance_secondary"][key]
        picked = [t for t in hs if t["pair"] in ("LSA-QE+Dense vs Dense", "LSA-QE+Dense vs LSA-QE")]
        if ds:
            picked += [t for t in ds if t["pair"] == "LSA-QE vs Dense"]
        for t in picked:
            delta = t.get("delta_mrr", t.get("delta"))
            pair = t["pair"].replace("LSA-QE+Dense", "Hybrid")
            mark = "" if "Hybrid" in pair else " ¹"
            rows.append(f"| {label} | {pair}{mark} | {signed(delta)} | [{signed(t['ci95'][0])}; {signed(t['ci95'][1])}]"
                        f" | {t['wins']}/{t['losses']}/{t['ties']} | {num(t['p_holm'], 4) if t['p_holm'] >= 1e-4 else '< 0,0001'}"
                        f" | {'Ya' if t['significant'] else 'Tidak'} |")
    return lines + rows


def main():
    hyb = json.loads((R / "33_hybrid_test.json").read_text(encoding="utf-8"))
    den = json.loads((R / "21_dense_comparison.json").read_text(encoding="utf-8"))
    out = ["# Hasil retrieval: Hybrid, Dense, dan LSA-QE pada data uji", "",
           "Dibuat oleh `scripts/34_hybrid_tables.py` dari `results/33_hybrid_test.json` dan "
           "`results/21_dense_comparison.json`. Data uji seed 1–10; nilai terbaik per baris dicetak tebal "
           "(median peringkat dan angka kegagalan: lebih kecil lebih baik).", "",
           f"Hybrid = fusi LSA-QE dan Dense dengan Reciprocal Rank Fusion, k = "
           f"{hyb['selected']['LSA-QE+Dense'].split('=')[1]}, dipilih pada data validasi seed 1–3 "
           "(keputusan 2026-12-24 di `reports/DECISIONS.md`). LSA-QE: k = 300, n = 10, γ = 2,0. "
           "Dense: `intfloat/multilingual-e5-base`. Analisis fusi bersifat eksploratif.", ""]
    for sub, sub_label in SUBSETS:
        u = hyb[sub]
        out += [f"## {sub_label}", ""]
        for scen, scen_label in SCENARIOS:
            block = u["overall"] if scen == "overall" else u["per_scenario"][scen]
            n = block["LSA-QE"]["n"]
            out += [f"### {scen_label} ({n:,} unit)".replace(",", "."), ""] + metric_table(block) + [""]
        out += ["### Uji signifikansi (semua skenario)", ""] + tests(u, den[sub]["units"]) + [""]
    out += ["Uji: selisih berpasangan per unit (metode pertama dikurangi kedua), bootstrap berstrata seed|skenario "
            "10.000 kali, Wilcoxon dua sisi, koreksi Holm, signifikan bila p Holm < 0,05 dan CI 95% tidak memuat 0. "
            "Pasangan Hybrid berasal dari keluarga uji fusi (5 pasangan, Holm per metrik).", "",
            "¹ LSA-QE vs Dense berasal dari keluarga uji Dense (3 pasangan; `results/21_dense_comparison.json`), "
            "yang tidak menguji Recall@5.", ""]
    path = R / "34_hybrid_tables.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
