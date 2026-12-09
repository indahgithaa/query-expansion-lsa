"""Faithfulness RAGAS 0.4.3 dengan juri Claude Haiku 5.5 untuk keempat metode (keputusan 2026-12-09 di
reports/DECISIONS.md). Menggantikan juri Qwen; hasil Qwen tetap disimpan apa adanya.

Pemakaian (venv terpisah, lihat requirements-judge.txt; kunci API dari variabel lingkungan ANTHROPIC_API_KEY):
  .venv-judge/Scripts/python scripts/29_claude_faithfulness.py smoke   14 pid uji yang sama dengan uji juri Qwen
  .venv-judge/Scripts/python scripts/29_claude_faithfulness.py full    seluruh 9.590 pid, permintaan langsung
  .venv-judge/Scripts/python scripts/29_claude_faithfulness.py batch   pid yang belum selesai lewat Message Batches API
                                                                       (harga 50%); dapat dilanjutkan bila terputus
full dan batch sama-sama melanjutkan dari haiku_faith_raw.jsonl dan mengirim permintaan yang identik.

Masukan disusun ulang dengan build_inputs skrip 08 (7.343 pid tiga metode) dan skrip 27 (2.247 pid Dense baru),
sehingga identik dengan masukan juri Qwen. Langkah per jawaban sama dengan Faithfulness.ascore RAGAS 0.4.3:
(1) pecah jawaban menjadi pernyataan, (2) NLI setiap pernyataan terhadap konteks yang digabung dengan baris baru,
(3) skor = pernyataan didukung / seluruh pernyataan. Teks prompt dibuat oleh kelas prompt RAGAS 0.4.3 itu sendiri
(StatementGeneratorPrompt, NLIStatementPrompt, BasePrompt.to_string) dan dikirim sebagai satu pesan user tanpa
system prompt, sama dengan InstructorLLM. Modul itu dimuat langsung dari paket ragas tanpa menjalankan
ragas/__init__.py, karena impor penuh menarik pandas yang DLL-nya diblokir kebijakan Windows di mesin ini.
Keluaran terstruktur memakai structured outputs Claude: skema dari model Pydantic keluaran RAGAS dengan transformasi
yang sama dengan messages.parse, lalu teks JSON divalidasi dengan model yang sama.

Pengaturan juri: claude-haiku-5-5, thinking dimatikan (setara enable_thinking=False pada Qwen), effort medium,
max_tokens 8.192. Temperatur tidak dikirim (Haiku 5.5 menolak nilai selain bawaan), sehingga dekode tidak greedy.

Keluaran:
- results/generation/haiku_faith_raw.jsonl        semua percobaan (append; dasar untuk melanjutkan)
- results/generation/faithfulness_haiku.jsonl     final 7.343 pid tiga metode   (skema sama dengan faithfulness.jsonl)
- results/generation/dense_faithfulness_haiku.jsonl  final 2.247 pid Dense
- results/generation/faithfulness_haiku_environment.json
- results/generation/haiku_batch_state.json        id batch yang sedang berjalan (dihapus setelah selesai)
- mode smoke: results/generation/faithfulness_haiku_smoke.jsonl dan perbandingan dengan juri Qwen
Pid bergalat dinilai ulang sekali pada eksekusi berikutnya; bila tetap galat bernilai kosong dan dilaporkan.
"""
import asyncio
import importlib.util
import json
import math
import platform
import sys
import time
import types
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import anthropic
import pydantic
from anthropic.lib._parse._transform import transformed_json_schema
from pydantic import TypeAdapter

from qe_lsa import config

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_TOKENS = 8192
CONCURRENCY = 16
MAX_ATTEMPTS = 2
PRINT_EVERY = 200
BATCH_CHUNK = 2000          # batas API 256 MB per batch; permintaan NLI ±20 KB
G = config.RESULTS_DIR / "generation"
RAW = G / "haiku_faith_raw.jsonl"
BATCH_STATE = G / "haiku_batch_state.json"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_ragas_prompts():
    """Impor ragas.metrics.collections.faithfulness.util tanpa menjalankan __init__ paket induknya."""
    root = Path(importlib.util.find_spec("ragas").origin).parent
    for pkg in ("ragas", "ragas.prompt", "ragas.prompt.metrics", "ragas.metrics", "ragas.metrics.collections",
                "ragas.metrics.collections.faithfulness"):
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(root.joinpath(*pkg.split(".")[1:]))]
        sys.modules[pkg] = mod
    import ragas.metrics.collections.faithfulness.util as util
    return util


R = _load_ragas_prompts()


def jsonl(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def build_inputs() -> tuple[list[dict], set, set]:
    s08, s27 = _script("08_kaggle_faithfulness"), _script("27_dense_faithfulness")
    main = s08.build_inputs()
    dense_ans = {r["pid"]: r["answer"] for r in jsonl(G / "dense_answers.jsonl")}
    dense = s27.build_inputs(config.RESULTS_DIR / "20_dense_test_runs.jsonl", dense_ans)
    main_pids, dense_pids = {r["pid"] for r in main}, set(dense)
    assert not main_pids & dense_pids
    # pid harus sama persis dengan yang dinilai juri Qwen
    assert main_pids == {r["pid"] for r in jsonl(G / "faithfulness.jsonl")}
    assert dense_pids == {r["pid"] for r in jsonl(G / "dense_faithfulness.jsonl")}
    return main + [dense[p] for p in sorted(dense)], main_pids, dense_pids


def statement_prompt(r) -> str:
    return R.StatementGeneratorPrompt().to_string(R.StatementGeneratorInput(question=r["question"], answer=r["answer"]))


def nli_prompt(r, statements) -> str:
    return R.NLIStatementPrompt().to_string(R.NLIStatementInput(context="\n".join(r["contexts"]),
                                                                statements=statements))


def params(prompt: str, output_model) -> dict:
    """Parameter permintaan yang sama untuk mode langsung dan batch."""
    fmt = {"type": "json_schema", "schema": transformed_json_schema(TypeAdapter(output_model))}
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": {"type": "disabled"},
            "output_config": {"effort": EFFORT, "format": fmt}, "messages": [{"role": "user", "content": prompt}]}


def read_message(msg, output_model, usage: dict):
    usage["input"] += msg.usage.input_tokens
    usage["output"] += msg.usage.output_tokens
    usage["models"].add(msg.model)
    if msg.stop_reason == "refusal":
        cat = msg.stop_details.category if msg.stop_details else None
        raise RuntimeError(f"Refusal: {cat}")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError(f"IncompleteOutput: max_tokens {MAX_TOKENS}")
    text = next((b.text for b in msg.content if b.type == "text"), None)
    try:
        return TypeAdapter(output_model).validate_json(text or "")
    except pydantic.ValidationError as e:
        raise RuntimeError(f"ParseError: stop_reason {msg.stop_reason}: {e}")


def new_record(pid: str) -> dict:
    return {"pid": pid, "faithfulness": None, "n_statements": 0, "n_supported": 0,
            "statements": [], "verdicts": [], "error": None}


def fill_verdicts(rec: dict, v):
    rec["verdicts"] = [{"statement": x.statement, "verdict": x.verdict, "reason": x.reason} for x in v.statements]
    rec["n_statements"] = len(v.statements)
    rec["n_supported"] = sum(1 if x.verdict else 0 for x in v.statements)
    score = rec["n_supported"] / rec["n_statements"] if rec["n_statements"] else float("nan")
    rec["faithfulness"] = None if math.isnan(score) else score


def finish(rec: dict, usage: dict, **extra) -> dict:
    rec["usage"] = {"input": usage["input"], "output": usage["output"], "model": sorted(usage["models"]), **extra}
    return rec


async def ask(client, prompt: str, output_model, usage: dict):
    return read_message(await client.messages.create(**params(prompt, output_model)), output_model, usage)


async def judge(client, sem, r):
    # urutan langkah identik dengan Faithfulness.ascore; detail pernyataan disimpan untuk audit
    async with sem:
        t0 = time.time()
        usage = {"input": 0, "output": 0, "models": set()}
        rec = new_record(r["pid"])
        try:
            s = await ask(client, statement_prompt(r), R.StatementGeneratorOutput, usage)
            rec["statements"] = s.statements
            if s.statements:
                fill_verdicts(rec, await ask(client, nli_prompt(r, s.statements), R.NLIStatementOutput, usage))
        except anthropic.APIError as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:1000]
        except RuntimeError as e:
            rec["error"] = str(e)[:1000]
        rec["seconds"] = round(time.time() - t0, 2)
        return finish(rec, usage)


async def run(items: list[dict], out_path: Path):
    client = anthropic.AsyncAnthropic(max_retries=8)
    sem = asyncio.Semaphore(CONCURRENCY)
    n = err = tin = tout = 0
    t_start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for fut in asyncio.as_completed([judge(client, sem, r) for r in items]):   # antrean mengalir
            rec = await fut
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            n += 1; err += rec["error"] is not None
            tin += rec["usage"]["input"]; tout += rec["usage"]["output"]
            if n % PRINT_EVERY == 0 or n == len(items):
                print(f"{n}/{len(items)}  galat {err}  token masuk {tin:,} keluar {tout:,}  "
                      f"{(time.time() - t_start) / 60:.0f} menit", flush=True)


def run_batches(client, key: str, requests: dict) -> dict:
    """Kirim permintaan sebagai batch (atau lanjutkan batch yang id-nya tersimpan), tunggu, kembalikan pid -> hasil."""
    state = json.loads(BATCH_STATE.read_text(encoding="utf-8")) if BATCH_STATE.exists() else {}
    if key in state:
        assert state[key]["pids"] == sorted(requests), "pid batch tersimpan berbeda dengan pid yang akan dinilai"
    else:
        pids, ids = sorted(requests), []
        for i in range(0, len(pids), BATCH_CHUNK):
            b = client.messages.batches.create(
                requests=[{"custom_id": p, "params": requests[p]} for p in pids[i:i + BATCH_CHUNK]])
            ids.append(b.id)
        state[key] = {"pids": pids, "batch_ids": ids}
        BATCH_STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"batch {key}: {len(pids)} permintaan dikirim ({', '.join(ids)})", flush=True)
    t_start = time.time()
    while True:
        batches = [client.messages.batches.retrieve(i) for i in state[key]["batch_ids"]]
        if all(b.processing_status == "ended" for b in batches):
            break
        c = [b.request_counts for b in batches]
        print(f"batch {key}: diproses {sum(x.processing for x in c)}, berhasil {sum(x.succeeded for x in c)}, "
              f"galat {sum(x.errored for x in c)}  {(time.time() - t_start) / 60:.0f} menit", flush=True)
        time.sleep(60)
    return {res.custom_id: res.result for i in state[key]["batch_ids"] for res in client.messages.batches.results(i)}


def batch_message(result, output_model, usage: dict):
    if result is None:
        raise RuntimeError("BatchError: hasil tidak ada")
    if result.type != "succeeded":
        detail = getattr(getattr(result, "error", None), "error", None)
        raise RuntimeError(f"BatchError: {result.type} {detail}"[:1000])
    return read_message(result.message, output_model, usage)


def batch(items: list[dict], main_pids: set, dense_pids: set):
    todo = {r["pid"]: r for r in pending(items)}
    if todo:
        client = anthropic.Anthropic(max_retries=8)
        recs = {p: new_record(p) for p in todo}
        usage = {p: {"input": 0, "output": 0, "models": set()} for p in todo}
        res = run_batches(client, "statements",
                          {p: params(statement_prompt(r), R.StatementGeneratorOutput) for p, r in todo.items()})
        nli = {}
        for p, rec in recs.items():
            try:
                rec["statements"] = batch_message(res.get(p), R.StatementGeneratorOutput, usage[p]).statements
                if rec["statements"]:
                    nli[p] = params(nli_prompt(todo[p], rec["statements"]), R.NLIStatementOutput)
            except RuntimeError as e:
                rec["error"] = str(e)[:1000]
        res = run_batches(client, "nli", nli) if nli else {}
        for p in nli:
            try:
                fill_verdicts(recs[p], batch_message(res.get(p), R.NLIStatementOutput, usage[p]))
            except RuntimeError as e:
                recs[p]["error"] = str(e)[:1000]
        with RAW.open("a", encoding="utf-8") as f:
            for p in sorted(recs):
                recs[p]["seconds"] = None
                f.write(json.dumps(finish(recs[p], usage[p], batch=True), ensure_ascii=False) + "\n")
        BATCH_STATE.unlink()
        print(f"batch selesai: {len(recs)} pid, galat {sum(r['error'] is not None for r in recs.values())}, token masuk "
              f"{sum(u['input'] for u in usage.values()):,} keluar {sum(u['output'] for u in usage.values()):,} "
              f"(ditagih 50%)")
    finalize(main_pids, dense_pids)


def best_records(path: Path) -> tuple[dict, dict]:
    """Per pid: catatan tanpa galat terakhir (bila tidak ada, catatan galat terakhir) dan jumlah percobaan."""
    best, attempts = {}, {}
    if path.exists():
        for r in jsonl(path):
            attempts[r["pid"]] = attempts.get(r["pid"], 0) + 1
            if r["error"] is None or r["pid"] not in best or best[r["pid"]]["error"] is not None:
                best[r["pid"]] = r
    return best, attempts


def pending(items: list[dict]) -> list[dict]:
    best, attempts = best_records(RAW)
    todo = [r for r in items if best.get(r["pid"], {"error": "belum"})["error"] is not None
            and attempts.get(r["pid"], 0) < MAX_ATTEMPTS]
    print(f"pid: {len(items)}, sudah bernilai/selesai: {len(items) - len(todo)}, dinilai sekarang: {len(todo)}")
    return todo


def write_environment():
    env = {k: version(k) for k in ("anthropic", "ragas", "pydantic")}
    resolved = sorted({m for r in jsonl(RAW) for m in r["usage"]["model"]}) if RAW.exists() else []
    env |= {"python": platform.python_version(), "model": MODEL, "resolved_models": resolved, "effort": EFFORT,
            "thinking": "disabled", "max_tokens": MAX_TOKENS, "temperature": "tidak dikirim (bawaan)",
            "concurrency": CONCURRENCY, "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (G / "faithfulness_haiku_environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")


def summary(rows: list[dict], label: str):
    vals = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    print(f"{label}: baris {len(rows)}, bernilai {len(vals)}, "
          f"tanpa pernyataan {sum(r['n_statements'] == 0 and r['error'] is None for r in rows)}, "
          f"galat {sum(r['error'] is not None for r in rows)}, rata-rata {sum(vals) / max(len(vals), 1):.4f}")


def smoke(items: list[dict]):
    keep = set(_script("08_kaggle_faithfulness").smoke_pids())
    out = G / "faithfulness_haiku_smoke.jsonl"
    out.unlink(missing_ok=True)
    asyncio.run(run([r for r in items if r["pid"] in keep], out))
    rows = jsonl(out)
    summary(rows, "Haiku smoke")
    qwen = {r["pid"]: r for r in jsonl(G / "faithfulness.jsonl")}
    print("pid               Qwen    Haiku   n_pernyataan Qwen/Haiku")
    for r in sorted(rows, key=lambda r: r["pid"]):
        q = qwen[r["pid"]]
        fmt = lambda x: "  -   " if x is None else f"{x:.3f}"
        print(f"{r['pid']}  {fmt(q['faithfulness'])}  {fmt(r['faithfulness'])}   {q['n_statements']}/{r['n_statements']}"
              + (f"   GALAT {r['error'][:120]}" if r["error"] else ""))
    write_environment()


def full(items: list[dict], main_pids: set, dense_pids: set):
    todo = pending(items)
    if todo:
        asyncio.run(run(todo, RAW))
    finalize(main_pids, dense_pids)


def finalize(main_pids: set, dense_pids: set):
    best, attempts = best_records(RAW)
    retry = [p for p, r in best.items() if r["error"] is not None and attempts[p] < MAX_ATTEMPTS]
    missing = (main_pids | dense_pids) - set(best)
    summary(list(best.values()), "kumulatif")
    write_environment()
    if missing or retry:
        print(f"belum final: {len(missing)} pid belum dinilai, {len(retry)} pid galat perlu dicoba ulang; "
              f"jalankan ulang perintah yang sama")
        return
    for pids, name in ((main_pids, "faithfulness_haiku.jsonl"), (dense_pids, "dense_faithfulness_haiku.jsonl")):
        rows = [{k: v for k, v in best[p].items() if k != "usage"} for p in sorted(pids)]
        with (G / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary(rows, name)
    print(f"galat tetap kosong: {sorted(p for p, r in best.items() if r['error'] is not None)}")


if __name__ == "__main__":
    items, main_pids, dense_pids = build_inputs()
    print(f"masukan: {len(main_pids)} pid tiga metode + {len(dense_pids)} pid Dense = {len(items)}")
    {"smoke": lambda: smoke(items), "full": lambda: full(items, main_pids, dense_pids),
     "batch": lambda: batch(items, main_pids, dense_pids)}[sys.argv[1]]()
