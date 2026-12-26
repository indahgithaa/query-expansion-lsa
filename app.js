// Antarmuka LSA-QE statis: pengguna memilih laporan lalu pertanyaan dataset; yang ditampilkan adalah keluaran asli
// uji skripsi (data/runs.json, dibuat web/build_runs.py): token, kata tambahan LSA, lima chunk BM25 berbobot,
// jawaban Qwen3.8-27B-INT4, dan jawaban acuan. Tidak ada retrieval langsung maupun pemanggilan LLM.
import { tokenize } from "./retrieval.js";
import { fetchBin } from "./embed.js";

{
  const $ = id => document.getElementById(id);
  const BASE = new URL("./", location.href);
  const DEFAULT = { report: "D029", qid: 63, scen: "TPL", seed: 2 };
  const PATIENT = /<[A-Z_]{2,}>/;  // penanda de-identifikasi: <NAMA>, <TGL>, <NO_REG>, <RS>, ...
  const CHECK = `<svg class="ok" viewBox="0 0 24 24" aria-label="chunk acuan masuk lima besar"><path d="M4 12.5l5 5L20 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const num = (x, d = 4) => x.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
  const sleep = ms => reduce ? Promise.resolve() : new Promise(r => setTimeout(r, ms));

  let meta, runs, byCid, run = 0;

  // ---------- pilihan laporan dan pertanyaan ----------
  const report = () => meta.reports.find(r => r.id === $("report").value);

  function fillReports() {
    const list = meta.reports.filter(r => runs[r.id]);
    $("report").innerHTML = list.map(r => `<option value="${r.id}">${r.id} · ${esc(r.name)}</option>`).join("");
    $("report").value = list.some(r => r.id === DEFAULT.report) ? DEFAULT.report : list[0].id;
  }

  // satu opsi per teks pertanyaan; bila teks yang sama diuji di beberapa pengulangan, dipakai pengulangan terkecil
  function fillQuestions(prefer) {
    const seen = new Map();
    for (const r of runs[$("report").value]) if (!seen.has(r.q)) seen.set(r.q, r);
    const items = [...seen.values()].sort((a, b) => a.qid - b.qid || (a.scen !== "TPL") - (b.scen !== "TPL") || a.seed - b.seed);
    const opt = r => `<option value="${r.seed}|${r.scen}|${r.qid}">${esc(r.q)}</option>`;
    const tpl = items.filter(r => r.scen === "TPL"), para = items.filter(r => r.scen !== "TPL");
    $("q").innerHTML = `<optgroup label="Kalimat asli dataset">${tpl.map(opt).join("")}</optgroup>`
      + (para.length ? `<optgroup label="Parafrase">${para.map(opt).join("")}</optgroup>` : "");
    if (prefer && [...$("q").options].some(o => o.value === prefer)) $("q").value = prefer;
  }

  const chosen = () => {
    const [seed, scen, qid] = $("q").value.split("|");
    return runs[$("report").value].find(r => r.seed === Number(seed) && r.scen === scen && r.qid === Number(qid));
  };

  function pills(r) {
    const rep = report();
    $("rep-l").textContent = rep ? `Laporan ${rep.id}, ${rep.n_chunks} chunk` : "Laporan";
    const c = r || chosen();
    $("q-info").textContent = c ? `Pengulangan ${c.seed} dari 10 · ${c.scen === "TPL" ? "kalimat asli dataset" : "parafrase"}` : "";
  }

  // ---------- cuplikan chunk: satu atau dua klausa dengan bobot term tertinggi ----------
  function snippet(text, weights) {
    if (PATIENT.test(text)) return null;
    const words = text.replace(/\s+/g, " ").trim().split(" ");
    const w = words.map(x => tokenize(x).reduce((a, t) => a + (weights.get(t) || 0), 0));
    // jendela dimulai di awal klausa (setelah . , ; : atau di awal chunk) dan berhenti di akhir kalimat bila < 13 kata
    const win = [];
    for (let i = 0; i < words.length; i++) {
      if (i > 0 && !/[.,;:!?)]$/.test(words[i - 1])) continue;
      let j = i;
      while (j < words.length && j - i < 13) { j++; if (/[.!?]$/.test(words[j - 1]) && j - i >= 6) break; }
      win.push([w.slice(i, j).reduce((a, b) => a + b, 0), i, j]);
    }
    win.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const pick = [win[0]];
    const second = win.find(([s, i, j]) => (j <= pick[0][1] || i >= pick[0][2]) && s >= pick[0][0] * 0.5 && s > 0);
    if (second) pick.push(second);
    return pick.sort((a, b) => a[1] - b[1]).map(([, i, j]) => {
      const frag = words.slice(i, j).join(" ");
      return `${i > 0 ? "… " : ""}${frag}${j >= words.length || /[.!?]$/.test(frag) ? "" : " …"}`;
    });
  }

  // ---------- jawaban: **tebal** -> hijau tebal ----------
  const md = s => esc(s).replace(/\*\*(.+?)\*\*/gs, "<strong>$1</strong>").replace(/^#+\s*/gm, "").replace(/^(\s*)\*\s+/gm, "$1• ");
  async function typeOut(text, my) {
    const out = $("out");
    out.classList.remove("done");
    if (reduce) { out.innerHTML = md(text); return; }
    const parts = text.split(/(\s+)/);
    for (let i = 1; i <= parts.length; i += 2) {
      if (my !== run) return;
      let s = parts.slice(0, i).join("");
      if ((s.match(/\*\*/g) || []).length % 2) s += "**";  // tutup tebal yang belum selesai
      out.innerHTML = md(s);
      await sleep(26);
    }
    out.innerHTML = md(text);
  }

  // jawaban acuan dari PDF: sambung baris yang terputus; pertahankan baris baru di akhir kalimat atau sebelum butir
  function unwrap(text) {
    const lines = text.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    return lines.reduce((out, line, i) => {
      if (i === 0) return line;
      const brk = /[.:;]$/.test(lines[i - 1]) || /^([-•*]|\d+[.)]|[a-z][.)])\s/.test(line);
      return out + (brk ? "\n" : " ") + line;
    }, "");
  }

  // kata tambahan yang muncul di jawaban acuan (kata tunggal atau gabungan dua kata, mis. "Strong Kids" -> strongkids)
  function wordsIn(text) {
    const t = tokenize(text.replace(/[-‐]/g, ""));
    const s = new Set(t);
    for (let i = 0; i + 1 < t.length; i++) s.add(t[i] + t[i + 1]);
    return s;
  }

  function reset() {
    $("ph").hidden = false;
    $("out").innerHTML = "";
    $("out").classList.remove("done");
    $("after").innerHTML = "";
    $("toks").innerHTML = "";
    $("exp").innerHTML = "";
    $("chunks").innerHTML = "";
  }

  // ---------- satu pencarian: animasi bertahap seperti video demo ----------
  async function show() {
    const r = chosen();
    if (!r) return;
    const my = ++run;
    $("go").disabled = true;
    reset();
    pills(r);
    try {
      const weights = new Map();
      for (const t of r.tokens) weights.set(t, (weights.get(t) || 0) + 1);
      for (const [t, , w] of r.exp) weights.set(t, (weights.get(t) || 0) + w);

      // 1. token
      if (!r.tokens.length) $("toks").innerHTML = `<p class="empty">Tidak ada token tersisa setelah stopword dibuang.</p>`;
      for (const t of r.tokens) {
        if (my !== run) return;
        $("toks").insertAdjacentHTML("beforeend", `<span class="tok fade">${esc(t)}</span>`);
        await sleep(140);
      }
      await sleep(250);

      // 2. kata tambahan
      const maxW = Math.max(...r.exp.map(x => x[2]), 1e-9);
      if (!r.exp.length) $("exp").innerHTML = `<p class="empty" style="grid-column:1/-1">Tidak ada token yang dikenal di ruang LSA, jadi tidak ada kata tambahan.</p>`;
      for (const [t, c, w] of r.exp) {
        if (my !== run) return;
        $("exp").insertAdjacentHTML("beforeend",
          `<span class="t fade" data-t="${esc(t)}">${esc(t)}</span><span class="c fade">${num(c)}</span>`
          + `<span class="b" style="width:${(w / maxW * 100).toFixed(1)}%"></span><span class="w fade">${num(w)}</span>`);
        await sleep(170);
      }
      await sleep(350);
      if (my !== run) return;
      const g = wordsIn(r.gold);
      for (const el of $("exp").querySelectorAll(".t")) if (g.has(el.dataset.t)) el.classList.add("ring");
      await sleep(400);

      // 3. lima chunk
      for (const [i, [cid, score]] of r.top.entries()) {
        if (my !== run) return;
        const sn = snippet(byCid.get(cid) ?? "", weights);
        $("chunks").insertAdjacentHTML("beforeend", `<li class="ch fade" data-cid="${esc(cid)}">
          <span class="n">${i + 1}</span><span><span class="id">${esc(cid)}</span>${cid === r.ref ? `<span class="ref">chunk acuan</span>` : ""}</span>
          <span class="s">${num(score)}</span>
          ${sn ? `<p>${sn.map(x => `<span>${esc(x)}</span>`).join("")}</p>` : `<p class="hid">cuplikan tidak ditampilkan (memuat data pasien)</p>`}
          ${cid === r.ref ? CHECK : ""}</li>`);
        await sleep(260);
      }
      await sleep(300);
      if (my !== run) return;
      $("chunks").querySelector(`[data-cid="${CSS.escape(r.ref)}"]`)?.classList.add("hit");
      if (!r.top.some(([c]) => c === r.ref)) $("chunks").insertAdjacentHTML("beforeend", `<li class="empty fade" style="padding:6px 10px">Chunk acuan ${esc(r.ref)} ada di peringkat ${r.rank}, di luar lima besar.</li>`);
      await sleep(500);
      if (my !== run) return;

      // jawaban
      $("ph").hidden = true;
      await typeOut(r.answer, my);
      if (my !== run) return;
      $("after").innerHTML = `<p class="note fade">Konteks: lima chunk teratas LSA-QE.</p>`;
      await sleep(600);
      if (my !== run) return;
      $("after").insertAdjacentHTML("beforeend", `<div class="goldbox fade" style="margin-top:14px">Jawaban acuan dataset: <b>${esc(unwrap(r.gold))}</b></div>`);
      $("out").classList.add("done");
    } finally {
      if (my === run) $("go").disabled = false;
    }
  }

  // ---------- peristiwa ----------
  $("f").addEventListener("submit", e => { e.preventDefault(); show(); });
  $("report").addEventListener("change", () => { run++; fillQuestions(); reset(); pills(); $("go").disabled = false; });
  $("q").addEventListener("change", () => pills());

  async function boot() {
    const get = f => fetchBin(new URL(f, BASE).href).then(b => JSON.parse(new TextDecoder().decode(b)));
    const [m, rs, cs] = await Promise.all(["data/meta.json", "data/runs.json", "data/chunks.json"].map(get));
    meta = m; runs = rs; byCid = new Map(cs);
    fillReports();
    fillQuestions(`${DEFAULT.seed}|${DEFAULT.scen}|${DEFAULT.qid}`);
    pills();
    $("report").disabled = $("q").disabled = $("go").disabled = false;
    $("load").hidden = true;
  }

  boot().catch(e => { $("load").hidden = true; $("ph").textContent = "Data gagal dimuat: " + e.message; });
}
