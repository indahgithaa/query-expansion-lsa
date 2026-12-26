// Antarmuka LSA-QE satu jendela. Dua sumber hasil:
//  - pertanyaan dataset pada pengulangan terpilih -> keluaran asli uji (data/runs.json, dibuat web/build_runs.py)
//  - pertanyaan lain -> LSA-QE langsung di browser (retrieval.js, LSA seluruh 120 laporan) + jawaban Claude
import { Index, tokenize } from "./retrieval.js";
import { fetchBin } from "./embed.js";

{
  const $ = id => document.getElementById(id);
  const BASE = new URL("./", location.href);
  const INSTRUCTION = "Anda adalah asisten ahli gizi klinik. Jawablah pertanyaan hanya berdasarkan konteks yang diberikan, "
    + "yang berasal dari laporan asuhan gizi seorang pasien. Jangan menambahkan informasi yang tidak terdapat "
    + "pada konteks. Apabila konteks tidak memuat jawaban, nyatakan bahwa informasi tersebut tidak tersedia "
    + "dalam konteks. Jawablah dalam bahasa Indonesia secara ringkas.";
  const DEFAULT = { report: "D029", seed: 2 };
  const PATIENT = /<[A-Z_]{2,}>/;  // penanda de-identifikasi: <NAMA>, <TGL>, <NO_REG>, <RS>, ...
  const CHECK = `<svg class="ok" viewBox="0 0 24 24" aria-label="chunk acuan masuk lima besar"><path d="M4 12.5l5 5L20 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const num = (x, d = 4) => x.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
  const key = s => s.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").replace(/[\s?.!]+$/, "").trim();
  const sleep = ms => reduce ? Promise.resolve() : new Promise(r => setTimeout(r, ms));

  let meta, runs, chunks, byCid, index = null, indexP = null, sample = null, run = 0;

  // ---------- pilihan laporan dan pengulangan ----------
  const report = () => meta.reports.find(r => r.id === $("report").value);
  const seedsOf = doc => [...new Set((runs[doc] || []).map(r => r.seed))].sort((a, b) => a - b);

  function fillReports() {
    $("report").innerHTML = meta.reports.map(r => `<option value="${r.id}">${r.id} · ${esc(r.name)}</option>`).join("");
    $("report").value = meta.reports.some(r => r.id === DEFAULT.report) ? DEFAULT.report : meta.reports[0].id;
  }

  function fillSeeds(prefer) {
    const s = seedsOf($("report").value);
    $("seed").innerHTML = s.length ? s.map(x => `<option value="${x}">Pengulangan ${x}</option>`).join("")
      : `<option value="">Tidak ada di data uji</option>`;
    $("seed").disabled = !s.length;
    if (s.includes(prefer)) $("seed").value = String(prefer);
    fillSuggestions();
  }

  function fillSuggestions() {
    const seed = Number($("seed").value);
    const list = (runs[$("report").value] || []).filter(r => r.seed === seed);
    $("qs").innerHTML = [...new Set(list.map(r => r.q))].map(q => `<option value="${esc(q)}"></option>`).join("");
  }

  function pills(scen) {
    const r = report();
    $("rep-l").textContent = r ? `Laporan ${r.id}, ${r.n_chunks} chunk` : "Laporan";
    const seed = $("seed").value;
    $("seed-l").textContent = scen === "BEBAS" ? "Pertanyaan bebas" : seed ? `Pengulangan ${seed}, ${scen || "TPL"}` : "Tidak ada di data uji";
  }

  // ---------- cuplikan chunk: satu atau dua jendela kata dengan bobot term tertinggi ----------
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
  const md = s => esc(s).replace(/\*\*(.+?)\*\*/gs, "<strong>$1</strong>").replace(/^#+\s*/gm, "");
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

  // kata tambahan yang muncul di teks (kata tunggal atau gabungan dua kata, mis. "Strong Kids" -> strongkids)
  function wordsIn(text) {
    const t = tokenize(text.replace(/[-‐]/g, ""));
    const s = new Set(t);
    for (let i = 0; i + 1 < t.length; i++) s.add(t[i] + t[i + 1]);
    return s;
  }

  // ---------- satu pencarian ----------
  async function search() {
    const text = $("q").value.trim(), doc = $("report").value;
    if (!text || !doc || !runs) return;
    const my = ++run;
    $("go").disabled = true;
    try {
      const k = key(text), cur = Number($("seed").value);
      const cands = (runs[doc] || []).filter(r => key(r.q) === k);
      const stored = cands.find(r => r.seed === cur) || cands[0];
      if (stored) {
        if (stored.seed !== cur) { $("seed").value = String(stored.seed); fillSuggestions(); }
        await show({ ...stored, live: false }, my);
      } else {
        await showLive(doc, text, my);
      }
    } finally {
      if (my === run) $("go").disabled = false;
    }
  }

  function reset(label) {
    $("ans-l").textContent = label;
    $("ph").textContent = "Jawaban akan muncul di sini.";
    $("ph").hidden = false;
    $("out").innerHTML = "";
    $("out").classList.remove("done");
    $("after").innerHTML = "";
    $("toks").innerHTML = "";
    $("exp").innerHTML = "";
    $("chunks").innerHTML = "";
  }

  async function showLive(doc, text, my) {
    reset("Jawaban, Claude");
    pills("BEBAS");
    if (!index) {
      $("ph").textContent = "Memuat indeks LSA (sekali per kunjungan)…";
      await indexP;
      if (my !== run) return;
    }
    const res = index.search(doc, text, null);
    const top = res.ranks["LSA-QE"].slice(0, 5).map(x => [index.chunks[x.row][0], x.score]);
    await show({
      live: true, q: text, tokens: res.tokens, top, ref: null,
      exp: res.expansion.map(x => [x.term, x.cos, x.weight]),
    }, my, true);
  }

  async function show(r, my, already) {
    if (!already) {
      reset("Jawaban, Qwen3.8-27B-INT4");
      pills(r.scen);
    }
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
    const ring = text => {
      const s = wordsIn(text);
      for (const el of $("exp").querySelectorAll(".t")) if (s.has(el.dataset.t)) el.classList.add("ring");
    };
    if (r.gold) { await sleep(350); if (my !== run) return; ring(r.gold); }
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
    if (r.ref) {
      await sleep(300);
      if (my !== run) return;
      $("chunks").querySelector(`[data-cid="${CSS.escape(r.ref)}"]`)?.classList.add("hit");
      if (!r.top.some(([c]) => c === r.ref)) $("chunks").insertAdjacentHTML("beforeend", `<li class="empty fade" style="padding:6px 10px">Chunk acuan ${esc(r.ref)} ada di peringkat ${r.rank}, di luar lima besar.</li>`);
    }
    await sleep(500);
    if (my !== run) return;

    // jawaban
    $("ph").hidden = true;
    if (!r.live) {
      await typeOut(r.answer, my);
      if (my !== run) return;
      $("after").innerHTML = `<p class="note fade">Konteks: lima chunk teratas LSA-QE.</p>`;
      await sleep(600);
      if (my !== run) return;
      $("after").insertAdjacentHTML("beforeend", `<div class="goldbox fade" style="margin-top:14px">Jawaban acuan dataset: <b>${esc(r.gold)}</b></div>`);
      $("out").classList.add("done");
      return;
    }
    if (!sample) {
      $("ph").hidden = false;
      $("ph").textContent = "Pembuatan jawaban memerlukan Claude dan tidak tersedia di tampilan ini. Proses retrieval tetap ditampilkan.";
      return;
    }
    const ctx = r.top.map(([cid], i) => `[${i + 1}] ${byCid.get(cid).trim()}`).join("\n\n");
    const prompt = `Instruksi:\n${INSTRUCTION}\n\nKonteks:\n${ctx}\n\nPertanyaan:\n${r.q}`;
    $("ph").hidden = false;
    $("ph").textContent = "Claude sedang menyusun jawaban dari lima chunk teratas…";
    try {
      const res = await sample(prompt, { onText: ({ text }) => { if (my === run) { $("ph").hidden = true; $("out").innerHTML = md(text); } } });
      if (my !== run) return;
      $("ph").hidden = true;
      $("out").innerHTML = md(res.text);
      $("out").classList.add("done");
      ring(res.text);
      $("after").innerHTML = `<p class="note fade">Konteks: lima chunk teratas LSA-QE.</p>`;
    } catch (e) {
      if (my !== run) return;
      $("ph").hidden = false;
      $("ph").textContent = e.code === "rate_limited" ? "Batas pemakaian Claude tercapai. Coba lagi sebentar lagi."
        : e.code === "not_granted" ? "Izin untuk Claude tidak diberikan, jadi jawaban tidak dibuat." : `Jawaban gagal dibuat: ${e.message || e}`;
    }
  }

  // ---------- peristiwa ----------
  $("f").addEventListener("submit", e => { e.preventDefault(); search(); });
  $("report").addEventListener("change", () => {
    run++;
    fillSeeds(Number($("seed").value));
    reset("Jawaban, Qwen3.8-27B-INT4");
    pills();
    $("go").disabled = !runs;
  });
  $("seed").addEventListener("change", () => {
    fillSuggestions();
    pills();
    if ($("q").value.trim()) search();
  });

  async function boot() {
    const get = f => fetchBin(new URL(f, BASE).href).then(b => new TextDecoder().decode(b));
    const [m, rs, cs] = await Promise.all(["data/meta.json", "data/runs.json", "data/chunks.json"].map(get));
    meta = JSON.parse(m); runs = JSON.parse(rs); chunks = JSON.parse(cs);
    byCid = new Map(chunks);
    fillReports();
    fillSeeds(DEFAULT.seed);
    pills();
    $("go").disabled = false;
    indexP = fetchBin(new URL("data/lsa_terms.f16.b64.txt", BASE).href).then(b => {
      index = new Index(meta, chunks, { lsaTerms: b.buffer });
      $("load").hidden = true;
    });
    indexP.catch(e => { $("load").hidden = true; console.error(e); });
  }

  boot().catch(e => { $("load").hidden = true; $("ph").textContent = "Data gagal dimuat: " + e.message; });
  window.claude?.use?.("sample").then(s => { sample = s; }).catch(() => {});
}
