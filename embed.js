// Encoder query e5-base di browser: tokenizer XLM-R (tokenizers.js) + ONNX int8 (onnxruntime-web, WASM).
// Model dipangkas ke 20.454 token korpus; id token asli dipetakan ke id baru sebelum masuk model.

export async function fetchBytes(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onBytes?.(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// berkas .b64.txt: biner yang disimpan sebagai teks base64 (agar disajikan sebagai halaman, bukan unduhan)
export function fromB64(bytes) {
  const txt = new TextDecoder().decode(bytes).trim();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(txt);
  const bin = atob(txt);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function fetchBin(url, onBytes) {
  const b = await fetchBytes(url, onBytes);
  return url.endsWith(".b64.txt") ? fromB64(b) : b;
}

export async function loadEncoder(base, manifest, onBytes) {
  const ort = await import(new URL("lib/ort.wasm.min.mjs", base).href);
  ort.env.wasm.wasmPaths = new URL("lib/", base).href;
  ort.env.wasm.numThreads = 1;
  const { Tokenizer } = await import(new URL("lib/tokenizers.min.mjs", base).href);
  const text = async f => new TextDecoder().decode(await fetchBytes(new URL(f, base).href, onBytes));
  const [tj, tc, vm] = await Promise.all(["model/tokenizer.json", "model/tokenizer_config.json", "model/vocab_map.json"].map(text));
  const tok = new Tokenizer(JSON.parse(tj), JSON.parse(tc));
  const map = new Map(JSON.parse(vm).map((o, n) => [o, n]));
  const parts = await Promise.all(manifest.parts.map(p => fetchBin(new URL("model/" + p, base).href, onBytes)));
  const model = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { model.set(p, o); o += p.length; }
  const sess = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  const unk = map.get(3);
  return async function embed(question) {
    let ids = tok.encode("query: " + question).ids;
    if (ids.length > 512) ids = [...ids.slice(0, 511), 2];
    const m = ids.map(i => map.get(i) ?? unk);
    const shape = [1, m.length];
    const out = await sess.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(m, BigInt), shape),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(m.length).fill(1n), shape),
    });
    return Float32Array.from(out.embedding.data);
  };
}
