"""Versi Label Studio dari kuesioner evaluasi ahli gizi (isi dan rubrik sama dengan versi Google Sheets).

Masukan : results/11_human_eval_items.csv
Keluaran: results/12_label_studio_tasks.json        (40 task, satu task = satu soal dengan jawaban A/B/C)
          results/12_label_studio_config.xml        (Settings > Labeling Interface > Code)
          results/12_label_studio_instructions.html (Settings > Annotation > Labeling Instructions)

Kunci label -> metode tetap hanya di results/11_human_eval_key.csv dan tidak ikut diunggah.
"""
import csv
import json
from xml.sax.saxutils import escape

from qe_lsa import config

LABELS = "ABC"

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
    ("Peringkat", "1, 2, atau 3", "Urutkan ketiga jawaban dalam satu soal: 1 = terbaik, 3 = terburuk. Peringkat yang "
     "sama boleh diberikan bila isi dua jawaban praktis sama."),
    ("Catatan", "Bebas", "Opsional, misalnya alasan penilaian atau kekeliruan yang ditemukan."),
]

BOX = "border:1px solid #c9c9c9; border-radius:6px; padding:12px; margin-bottom:16px"


def choices(name, to, values, label):
    opts = "".join(f'<Choice value="{escape(v)}"/>' for v in values)
    return (f'<Header value="{label}" size="6"/>'
            f'<Choices name="{name}" toName="{to}" choice="single-radio" showInline="true" required="true" '
            f'requiredMessage="{label} jawaban belum diisi">{opts}</Choices>')


def build_config():
    parts = ['<View>',
             '<Header value="Soal $item_id ($qtype)" size="3"/>',
             f'<View style="{BOX}; background:#f4f6fb">',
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
                  choices(f"kebenaran_{k}", to, list("12345"), "Kebenaran (1-5)"),
                  choices(f"kelengkapan_{k}", to, list("12345"), "Kelengkapan (1-5)"),
                  choices(f"keamanan_{k}", to, ["Aman", "Berpotensi menyesatkan"], "Keamanan Klinis"),
                  choices(f"peringkat_{k}", to, list("123"), "Peringkat dalam soal ini (1 = terbaik)"),
                  '<Header value="Catatan (opsional)" size="6"/>',
                  f'<TextArea name="catatan_{k}" toName="{to}" rows="2" maxSubmissions="1" editable="true"/>',
                  '</View></View>']
    parts.append('</View>')
    return "\n".join(parts) + "\n"


def build_instructions():
    rows = "".join(f"<tr><td><b>{escape(a)}</b></td><td>{escape(b)}</td><td>{escape(c)}</td></tr>"
                   for a, b, c in RUBRIC)
    return f"""<h3>Kuesioner Validasi Ahli Gizi: Kualitas Jawaban Sistem Tanya-Jawab Asuhan Gizi Klinik</h3>
<p>Terdapat 40 soal. Setiap soal berisi satu pertanyaan, satu jawaban acuan dari laporan asuhan gizi, dan tiga
jawaban sistem berlabel A, B, dan C. Ketiga jawaban berasal dari tiga variasi sistem dengan urutan yang diacak,
sehingga label tidak menunjukkan variasi tertentu.</p>
<ol>
<li>Baca pertanyaan dan jawaban acuan, lalu nilai jawaban A, B, dan C satu per satu, kemudian klik Submit.</li>
<li>Jawaban acuan menjadi patokan utama. Informasi tambahan yang benar secara klinis tetapi tidak ada di jawaban
acuan tidak mengurangi nilai Kebenaran.</li>
<li>Jawaban yang menyatakan informasi tidak tersedia, padahal jawaban acuan memuat jawabannya, diberi nilai
Kebenaran 1 dan Kelengkapan 1.</li>
<li>Semua penilaian wajib diisi kecuali Catatan. Kuesioner boleh diisi bertahap.</li>
</ol>
<table border="1" cellpadding="4" style="border-collapse:collapse">
<tr><th>Kriteria</th><th>Nilai</th><th>Keterangan</th></tr>{rows}</table>
"""


def main():
    with (config.RESULTS_DIR / "11_human_eval_items.csv").open(encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    tasks = {}
    for r in items:
        t = tasks.setdefault(r["item_id"], {"data": {"item_id": r["item_id"], "qtype": r["qtype"],
                                                     "question": r["question"], "reference": r["reference"]}})
        t["data"][f"answer_{r['label'].lower()}"] = r["answer"]
    tasks = [tasks[k] for k in sorted(tasks)]
    assert len(tasks) == 40 and all(len(t["data"]) == 7 for t in tasks)

    out = config.RESULTS_DIR
    (out / "12_label_studio_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n",
                                                     encoding="utf-8")
    (out / "12_label_studio_config.xml").write_text(build_config(), encoding="utf-8")
    (out / "12_label_studio_instructions.html").write_text(build_instructions(), encoding="utf-8")
    print(f"task: {len(tasks)}, jawaban: {sum(1 for t in tasks for k in t['data'] if k.startswith('answer_'))}")


if __name__ == "__main__":
    main()
