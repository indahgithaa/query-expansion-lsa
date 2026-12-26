// Retrieval di browser: BM25, LSA-QE, Dense, dan fusi; port dari qe_lsa (Python).
// LSI dan LSI+Dense dinonaktifkan untuk saat ini (bagian yang di-comment di bawah).
// Indeks dibangun dari seluruh 120 laporan; pencarian selalu di dalam satu laporan target.

export function normalize(text) {
  return text.normalize("NFKC")
    .replace(/#U([0-9A-Fa-f]{4})/g, (_, h) => String.fromCharCode(parseInt(h, 16)))
    .replaceAll("\u2060", "");
}

export function tokenize(text) {
  return normalize(text).toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
}

const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    t[h] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return t;
})();

// matriks float16: uint32 baris, uint32 dimensi, lalu float16[baris*dimensi]
function readF16(buf) {
  const [rows, dim] = new Uint32Array(buf, 0, 2);
  const h = new Uint16Array(buf, 8, rows * dim);
  const v = new Float32Array(rows * dim);
  for (let i = 0; i < v.length; i++) v[i] = F16[h[i]];
  return { rows, dim, v };
}

function counts(tokens) {
  const m = new Map();
  for (const t of tokens) m.set(t, (m.get(t) || 0) + 1);
  return m;
}

class BM25 {
  constructor(tokens, { k1, b, epsilon }) {
    const n = tokens.length;
    const dl = tokens.map(t => t.length);
    const avgdl = dl.reduce((a, x) => a + x, 0) / n;
    const denom = dl.map(l => k1 * (1 - b + b * l / avgdl));
    const tf = new Map();
    tokens.forEach((toks, i) => { for (const [t, c] of counts(toks)) { if (!tf.has(t)) tf.set(t, []); tf.get(t).push([i, c]); } });
    const raw = new Map();
    let sum = 0;
    for (const [t, p] of tf) { const v = Math.log((n - p.length + 0.5) / (p.length + 0.5)); raw.set(t, v); sum += v; }
    const mean = sum / raw.size;
    this.n = n;
    this.post = new Map();
    for (const [t, p] of tf) {
      const idf = raw.get(t) < 0 ? epsilon * mean : raw.get(t);
      this.post.set(t, p.map(([i, f]) => [i, idf * f * (k1 + 1) / (f + denom[i])]));
    }
  }
  // Persamaan 2.3: skor(d, w) = sum_t w_t * BM25(t, d); w = Map term -> bobot
  score(w) {
    const s = new Float64Array(this.n);
    for (const t of [...w.keys()].sort()) {
      const p = this.post.get(t);
      if (p && w.get(t) > 0) for (const [i, v] of p) s[i] += w.get(t) * v;
    }
    return s;
  }
}

export function minmax(s) {
  let lo = Infinity, hi = -Infinity;
  for (const x of s) { if (x < lo) lo = x; if (x > hi) hi = x; }
  return hi > lo ? s.map(x => (x - lo) / (hi - lo)) : s.map(() => 0);
}

export function order(s) {
  return [...s.keys()].sort((a, b) => (s[b] - s[a]) || (a - b));
}

export function fuse(a, b, cfg) {
  const [kind, v] = cfg.split("=");
  const p = Number(v);
  if (kind === "cc") { const x = minmax(a), y = minmax(b); return x.map((xi, i) => p * xi + (1 - p) * y[i]); }
  const pos = s => { const r = new Float64Array(s.length); order(s).forEach((i, j) => { r[i] = j + 1; }); return r; };
  const ra = pos(a), rb = pos(b);
  return ra.map((r, i) => 1 / (p + r) + 1 / (p + rb[i]));
}

export class Index {
  // meta: meta.json; chunks: [[cid, teks]]; bufs: {lsaTerms, dense} sebagai ArrayBuffer
  constructor(meta, chunks, bufs) {
    this.meta = meta;
    this.chunks = chunks;
    this.stop = new Set(meta.stopwords);
    this.vocab = meta.lsa_vocab;
    this.term = new Map(meta.lsa_vocab.map((t, i) => [t, i]));
    this.lt = readF16(bufs.lsaTerms);
    // this.lc = readF16(bufs.lsiChunks);  // LSI (dinonaktifkan)
    this.de = bufs.dense ? readF16(bufs.dense) : null;  // opsional: halaman utama hanya memakai LSA-QE
    this.range = new Map();
    chunks.forEach(([cid], i) => {
      const d = cid.split(":")[0];
      const r = this.range.get(d);
      if (r) r[1] = i + 1; else this.range.set(d, [i, i + 1]);
    });
    this.bm = new Map();
  }
  rows(doc) { const [a, b] = this.range.get(doc); return Array.from({ length: b - a }, (_, i) => a + i); }
  query(text) { return tokenize(text).filter(t => !this.stop.has(t)); }
  bm25(doc, w) {
    if (!this.bm.has(doc)) this.bm.set(doc, new BM25(this.rows(doc).map(i => tokenize(this.chunks[i][1])), this.meta.bm25));
    return this.bm.get(doc).score(w);
  }
  // Subbab 4.7: centroid vektor token pertanyaan, n term kosinus tertinggi (di luar token pertanyaan),
  // bobot w_t = count_q(t) + gamma * |q| * e_t, e_t = kosinus ternormalisasi atas term terpilih
  expand(q) {
    const { n_terms, gamma } = this.meta.lsaqe;
    const { dim, v: m } = this.lt;
    const w = counts(q);
    const ids = q.map(t => this.term.get(t)).filter(j => j !== undefined);
    if (!ids.length) return { w, sel: [] };
    const cen = new Float64Array(dim);
    for (const j of ids) for (let d = 0; d < dim; d++) cen[d] += m[j * dim + d];
    for (let d = 0; d < dim; d++) cen[d] /= ids.length;
    const norm = Math.hypot(...cen);
    if (norm === 0) return { w, sel: [] };
    const ex = new Set(q), cand = [];
    for (let j = 0; j < this.vocab.length; j++) {
      let c = 0;
      for (let d = 0, o = j * dim; d < dim; d++) c += m[o + d] * cen[d];
      c /= norm;
      if (c > 0 && !ex.has(this.vocab[j])) cand.push([this.vocab[j], c]);
    }
    cand.sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    const sel = cand.slice(0, n_terms);
    const total = sel.reduce((a, x) => a + x[1], 0);
    const scale = gamma * q.length;
    for (const [t, c] of sel) w.set(t, (w.get(t) || 0) + scale * c / total);
    return { w, sel: sel.map(([t, c]) => ({ term: t, cos: c, weight: scale * c / total })) };
  }
  /* LSI (dinonaktifkan untuk saat ini)
  lsi(doc, q) {
    const { dim, v: m } = this.lt;
    const ids = q.map(t => this.term.get(t)).filter(j => j !== undefined);
    const rows = this.rows(doc);
    if (!ids.length) return new Float64Array(rows.length);
    const cen = new Float64Array(dim);
    for (const j of ids) for (let d = 0; d < dim; d++) cen[d] += m[j * dim + d];
    const norm = Math.hypot(...cen);
    if (norm === 0) return new Float64Array(rows.length);
    return this.dot(this.lc, rows, cen.map(x => x / norm));
  }
  */
  dense(doc, qvec) { return this.dot(this.de, this.rows(doc), qvec); }
  dot({ dim, v: m }, rows, v) {
    return Float64Array.from(rows, r => {
      let s = 0;
      for (let d = 0, o = r * dim; d < dim; d++) s += m[o + d] * v[d];
      return s;
    });
  }
  // semua skor untuk satu pertanyaan; qvec = embedding query e5 (atau null bila belum siap)
  search(doc, text, qvec) {
    const q = this.query(text);
    const ex = this.expand(q);
    const s = { "LSA-QE": this.bm25(doc, ex.w), BM25: this.bm25(doc, counts(q)) };
    // s.LSI = this.lsi(doc, q);  // dinonaktifkan
    if (qvec) {
      s.Dense = this.dense(doc, qvec);
      s["BM25+Dense"] = fuse(s.BM25, s.Dense, this.meta.fusion["BM25+Dense"]);
      // s["LSI+Dense"] = fuse(s.LSI, s.Dense, this.meta.fusion["LSI+Dense"]);  // dinonaktifkan
    }
    const rows = this.rows(doc);
    const out = {};
    for (const [m, sc] of Object.entries(s)) out[m] = order(sc).map(i => ({ row: rows[i], score: sc[i] }));
    return { tokens: q, expansion: ex.sel, ranks: out };
  }
}
