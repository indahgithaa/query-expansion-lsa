"""Lampiran skripsi: pertanyaan, jawaban acuan, jawaban sistem, dan penilaian dua ahli gizi pada 40 soal.

Rincian kasus tidak ditampilkan karena sebagian memuat tanggal lahir dan tanggal masuk rumah sakit pasien.
Yang diubah dari teks asli hanya tata letak (jeda baris jawaban acuan, tanda butir) dan inisial pasien pada S09.

Masukan : results/26_human_eval_pairs_tasks.json dan masukan scripts/31_human_eval_analysis.py
Keluaran: results/32_human_eval_appendix.md
"""
import importlib.util
import json
import re

from qe_lsa import config

R = config.RESULTS_DIR
BULLET = re.compile(r"^\s*(?:[•▪\-–*o]\s|\d+[.)]\s|[A-Z]{2}[ -]?\d|\[?[A-Z]{2} \d)")
INITIAL = re.compile(r"\bAn\. ?FT\b")


def _analysis():
    spec = importlib.util.spec_from_file_location("human_eval", config.ROOT / "scripts" / "31_human_eval_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unwrap(text):
    """Gabungkan jeda baris bawaan PDF, kecuali di depan baris kosong atau butir baru; kata tidak berubah."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if out and out[-1] and line and not BULLET.match(line):
            out[-1] += " " + line
        else:
            out.append(line)
    joined = "\n".join(out)
    assert joined.split() == text.split()
    return joined


def md(text):
    """Teks apa adanya dalam Markdown: simbol dinetralkan, setiap baris dipertahankan."""
    lines = []
    for line in text.strip().split("\n"):
        indent = (len(line) - len(line.lstrip())) // 4
        line = re.sub(r"^\*\s+", "• ", line.strip())
        line = re.sub(r"([\\*_<>\[\]#`|~])", r"\\\1", line)
        line = re.sub(r"^(\d+)([.)])\s+", r"\1\\\2 ", line)
        line = re.sub(r"^([-+])\s", r"\\\1 ", line)
        lines.append("&nbsp;" * 4 * indent + line)
    blocks = re.split(r"\n{2,}", "\n".join(lines))
    return "\n\n".join(b.replace("\n", "  \n") for b in blocks)


def main():
    df, items = _analysis().load()
    tasks = {t["data"]["item_id"]: t["data"]
             for t in json.loads((R / "26_human_eval_pairs_tasks.json").read_text(encoding="utf-8"))}
    L = ["# Lampiran: Jawaban Sistem dan Penilaian Ahli Gizi", "",
         "Lampiran ini memuat 40 soal yang dinilai oleh dua ahli gizi (P1 dan P2). Saat penilaian, ahli hanya melihat "
         "label A dan B tanpa nama metode. Kebenaran dan Kelengkapan dinilai pada skala 1 sampai 5. Rincian kasus pasien "
         "yang dilihat ahli tidak ditampilkan untuk menjaga kerahasiaan. Tanda \\<RS\\> dan \\<NAMA\\> adalah penyamaran "
         "identitas. Teks jawaban sistem ditampilkan sebagaimana dihasilkan, termasuk bila isinya keliru.", ""]
    for it in items.itertuples():
        t = tasks[it.item_id]
        rows = df[df.item_id == it.item_id].set_index("label")
        ref, n = INITIAL.subn("An. <NAMA>", t["reference"])
        assert (n > 0) == (it.item_id == "S09")
        L += [f"## Soal {it.item_id}", "",
              f"Tipe: {it.qtype}. Skenario: {it.scenario}. Laporan: {t['case'].splitlines()[0].removeprefix('Kasus ')}.", "",
              f"**Pertanyaan:** {md(t['question'])}", "", "**Jawaban acuan:**", "", md(unwrap(ref)), ""]
        for lab in "AB":
            L += [f"**Jawaban {lab} ({rows.loc[lab, 'method']}):**", "", md(t[f"answer_{lab.lower()}"]), ""]
        L += ["| Jawaban | Kebenaran P1 | Kebenaran P2 | Kelengkapan P1 | Kelengkapan P2 | Keamanan P1 | Keamanan P2 |",
              "|---|---|---|---|---|---|---|"]
        for lab in "AB":
            r = rows.loc[lab]
            safe = ["Berpotensi menyesatkan" if r[f"unsafe_{p}"] else "Aman" for p in ("P1", "P2")]
            L.append(f"| {lab} ({r.method}) | {r.kebenaran_P1} | {r.kebenaran_P2} | {r.kelengkapan_P1} | "
                     f"{r.kelengkapan_P2} | {safe[0]} | {safe[1]} |")
        pref = [x if x == "Sama" else f"{x} lebih baik ({rows.loc[x, 'method']})" for x in (it.label_P1, it.label_P2)]
        L += ["", f"Preferensi P1: {pref[0]}. Preferensi P2: {pref[1]}.", ""]
        for lab in "AB":
            for p in ("P1", "P2"):
                if note := rows.loc[lab, f"catatan_{p}"].strip():
                    L += [f"Catatan {p} untuk jawaban {lab}: {md(note)}", ""]
    path = R / "32_human_eval_appendix.md"
    path.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"{path.name}: {len(items)} soal, {len(df)} jawaban")


if __name__ == "__main__":
    main()
