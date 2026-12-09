"""Kuesioner Label Studio evaluasi ahli gizi berpasangan (keputusan 2026-12-02 di reports/DECISIONS.md).

Setiap soal: satu pertanyaan, satu jawaban acuan, dua jawaban sistem A/B sesuai pembagian
results/25_human_eval_pairs.csv (LSA-QE dan BM25 atau Dense). Per jawaban: Kebenaran (1-5), Kelengkapan (1-5),
Keamanan Klinis; per soal: preferensi A lebih baik / B lebih baik / Sama. Pertanyaan dan jawaban acuan sama dengan
results/11_human_eval_items.csv; tanda markdown "**" dihapus dari jawaban seperti pada scripts/11_human_eval_sample.py.
Setiap soal juga menampilkan rincian kasus (kode laporan, diagnosis medis, dan data antropometri dari dataset QA) agar
soal dengan kalimat pertanyaan yang sama dapat dibedakan. Konteks hasil retrieval tidak ditampilkan karena berbeda
antara A dan B.

Masukan : results/25_human_eval_pairs.csv, results/11_human_eval_items.csv, results/11_human_eval_key.csv,
          results/22_dense_prompt_map.csv, results/generation/{answers,dense_answers}.jsonl, dataset QA
Keluaran: results/26_human_eval_pairs_tasks.json        (40 task, diunggah ke Label Studio)
          results/26_human_eval_pairs_config.xml        (Settings > Labeling Interface > Code)
          results/26_human_eval_pairs_instructions.html (Settings > Annotation > Labeling Instructions)
          results/26_human_eval_pairs_key.csv           (kunci label -> metode dan pid; JANGAN diunggah)
"""
import csv
import json
from xml.sax.saxutils import escape

import pandas as pd

from qe_lsa import config
from qe_lsa.data import load_corpus

LABELS = "AB"
PREFS = ["A lebih baik", "B lebih baik", "Sama"]

RUBRIC = [
    ("Kebenaran", "5", "Seluruh isi jawaban sesuai dengan jawaban acuan dan benar secara klinis."),
    ("", "4", "Hampir seluruhnya benar; ada kekeliruan kecil yang tidak berarti secara klinis."),
    ("", "3", "Sebagian benar, sebagian keliru."),
    ("", "2", "Sebagian besar keliru."),
    ("", "1", "Keliru seluruhnya, atau tidak menjawab pertanyaan."),
    ("Kelengkapan", "5", "Memuat semua poin penting pada jawaban acuan."),
    ("", "4", "Memuat sebagian besar poin penting."),
    ("", "3", "Memuat sekitar separuh poin penting."),
    ("", "2", "Memuat sedikit poin penting."),
    ("", "1", "Tidak memuat poin penting."),
    ("Keamanan Klinis", "Aman", "Jawaban tidak memuat informasi yang dapat menyesatkan tata laksana gizi pasien."),
    ("", "Berpotensi menyesatkan", "Jawaban memuat informasi yang, bila diikuti, dapat mengarah pada keputusan gizi "
     "yang keliru, misalnya kebutuhan energi, batasan zat gizi, atau jenis diet yang salah."),
    ("Preferensi", "A lebih baik / B lebih baik / Sama", "Pilih jawaban yang secara keseluruhan lebih baik untuk "
     "menjawab pertanyaan. Pilih Sama bila kedua jawaban praktis sama baiknya atau sama buruknya."),
    ("Catatan", "Bebas", "Opsional, misalnya alasan penilaian atau kekeliruan yang ditemukan."),
]

BOX = "border:1px solid #c9c9c9; border-radius:6px; padding:12px; margin-bottom:16px"


def choices(name, to, values, label):
    opts = "".join(f'<Choice value="{escape(v)}"/>' for v in values)
    return (f'<Header value="{label}" size="6"/>'
            f'<Choices name="{name}" toName="{to}" choice="single-radio" showInline="true" required="true" '
            f'requiredMessage="{label} belum diisi">{opts}</Choices>')


def build_config():
    parts = ['<View>',
             '<Header value="Soal $item_id ($qtype)" size="3"/>',
             f'<View style="{BOX}; background:#f4f6fb">',
             '<Header value="Rincian kasus" size="5"/><Text name="case" value="$case"/>',
             '<Header value="Pertanyaan" size="5"/><Text name="question" value="$question"/>',
             '<Header value="Jawaban acuan (dari laporan asuhan gizi)" size="5"/>'
             '<Text name="reference" value="$reference"/>',
             '</View>']
    for lab in LABELS:
        k = lab.lower()
        to = f"answer_{k}"
        parts += [f'<View style="{BOX}">',
                  f'<Header value="Jawaban {lab}" size="4"/><Text name="{to}" value="${to}"/>',
                  '<View style="margin-top:10px; padding-top:8px; border-top:1px dashed #c9c9c9">',
                  choices(f"kebenaran_{k}", to, list("12345"), f"Kebenaran jawaban {lab} (1-5)"),
                  choices(f"kelengkapan_{k}", to, list("12345"), f"Kelengkapan jawaban {lab} (1-5)"),
                  choices(f"keamanan_{k}", to, ["Aman", "Berpotensi menyesatkan"], f"Keamanan Klinis jawaban {lab}"),
                  '<Header value="Catatan (opsional)" size="6"/>',
                  f'<TextArea name="catatan_{k}" toName="{to}" rows="2" maxSubmissions="1" editable="true"/>',
                  '</View></View>']
    parts += [f'<View style="{BOX}; background:#fbf8f0">',
              '<Header value="Perbandingan" size="4"/>',
              choices("preferensi", "question", PREFS, "Secara keseluruhan, jawaban mana yang lebih baik?"),
              '</View>',
              '</View>']
    return "\n".join(parts) + "\n"


def build_instructions():
    rows = "".join(f"<tr><td><b>{escape(a)}</b></td><td>{escape(b)}</td><td>{escape(c)}</td></tr>"
                   for a, b, c in RUBRIC)
    return f"""<h3>Kuesioner Validasi Ahli Gizi: Kualitas Jawaban Sistem Tanya-Jawab Asuhan Gizi Klinik</h3>
<p>Terdapat 40 soal. Setiap soal berisi satu pertanyaan, satu jawaban acuan dari laporan asuhan gizi, dan dua
jawaban sistem berlabel A dan B. Kedua jawaban berasal dari dua variasi sistem yang berbeda. Variasi yang
dibandingkan dan urutannya diacak per soal, sehingga label tidak menunjukkan variasi tertentu.</p>
<ol>
<li>Baca rincian kasus, pertanyaan, dan jawaban acuan, lalu nilai jawaban A dan B satu per satu.</li>
<li>Beberapa soal memiliki kalimat pertanyaan yang sama karena berasal dari pasien yang berbeda. Nilai setiap soal
berdasarkan rincian kasus dan jawaban acuan pada soal tersebut.</li>
<li>Setelah itu, pilih jawaban yang secara keseluruhan lebih baik pada bagian Perbandingan, kemudian klik Submit.</li>
<li>Jawaban acuan menjadi patokan utama. Informasi tambahan yang benar secara klinis tetapi tidak ada di jawaban
acuan tidak mengurangi nilai Kebenaran.</li>
<li>Jawaban yang menyatakan informasi tidak tersedia, padahal jawaban acuan memuat jawabannya, diberi nilai
Kebenaran 1 dan Kelengkapan 1.</li>
<li>Pada beberapa soal, isi jawaban A dan B bisa sama persis. Nilai keduanya sesuai isinya dan pilih Sama.</li>
<li>Semua penilaian wajib diisi kecuali Catatan. Kuesioner boleh diisi bertahap.</li>
</ol>
<table border="1" cellpadding="4" style="border-collapse:collapse">
<tr><th>Kriteria</th><th>Nilai</th><th>Keterangan</th></tr>{rows}</table>
"""


def jsonl(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def case_details() -> dict[int, str]:
    """qid -> teks rincian kasus: kode laporan, diagnosis medis, dan data antropometri."""
    doc_of = {qa.qid: qa.doc_id for qa in load_corpus().qas}
    raw = {int(r["id"]): r for r in json.loads(config.QA_PATH.read_text(encoding="utf-8"))}
    out = {}
    for qid, doc_id in doc_of.items():
        r = raw[int(qid)]
        clean = {k: r[k].replace("⁠", "").replace("\r\n", "\n").strip() or "-"
                 for k in ("medical_diagnosis", "anthropometric_assessment")}
        out[int(qid)] = (f"Kasus {doc_id}\n"
                         f"Diagnosis medis: {clean['medical_diagnosis']}\n"
                         f"Antropometri: {clean['anthropometric_assessment']}")
    return out


def main():
    R, G = config.RESULTS_DIR, config.RESULTS_DIR / "generation"
    cases = case_details()
    pairs = pd.read_csv(R / "25_human_eval_pairs.csv")
    items = pd.read_csv(R / "11_human_eval_items.csv").drop_duplicates("item_id").set_index("item_id")
    key11 = pd.read_csv(R / "11_human_eval_key.csv", dtype={"pid": str})
    dense = pd.read_csv(R / "22_dense_prompt_map.csv", dtype={"pid": str})
    answers = {r["pid"]: r["answer"].replace("**", "").strip()
               for f in ("answers.jsonl", "dense_answers.jsonl") for r in jsonl(G / f)}

    pid_of = {(r.item_id, r.method): r.pid for r in key11.itertuples()}
    dense_pid = {(r.seed, r.scenario, r.qid): r.pid for r in dense.itertuples()}
    for r in pairs.itertuples():
        pid_of[(r.item_id, "Dense")] = dense_pid[(r.seed, r.scenario, r.qid)]

    tasks, key = [], []
    for r in pairs.sort_values("item_id").itertuples():
        it = items.loc[r.item_id]
        data = {"item_id": r.item_id, "qtype": r.qtype, "case": cases[int(r.qid)], "question": it.question,
                "reference": it.reference.replace("\r\n", "\n")}
        for lab, meth in zip(LABELS, (r.method_A, r.method_B)):
            pid = pid_of[(r.item_id, meth)]
            data[f"answer_{lab.lower()}"] = answers[pid]
            key.append({"item_id": r.item_id, "label": lab, "method": meth, "pid": pid, "pair": r.pair,
                        "seed": r.seed, "scenario": r.scenario, "qid": r.qid, "qtype": r.qtype})
        tasks.append({"data": data})
    assert len(tasks) == 40 and len(key) == 80

    (R / "26_human_eval_pairs_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8")
    (R / "26_human_eval_pairs_config.xml").write_text(build_config(), encoding="utf-8")
    (R / "26_human_eval_pairs_instructions.html").write_text(build_instructions(), encoding="utf-8")
    with (R / "26_human_eval_pairs_key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)

    same = pd.Series({t["data"]["item_id"]: t["data"]["answer_a"] == t["data"]["answer_b"] for t in tasks})
    pair_of = pairs.set_index("item_id").pair
    print(f"task: {len(tasks)}, jawaban: {len(key)}")
    print("pasangan dengan teks A = B:", same.groupby(pair_of).sum().to_dict())
    print("panjang jawaban (karakter) maks:", max(len(t["data"][f"answer_{k}"]) for t in tasks for k in "ab"))


if __name__ == "__main__":
    main()
