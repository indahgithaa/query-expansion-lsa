"""Mengunci konfigurasi Dense sebelum data pengujian dipakai (keputusan 2026-12-02 di reports/DECISIONS.md).

Model = hasil seleksi validasi di results/18_dense_dev_selection.json. Menyimpan revisi model, pengaturan, versi
library, dan hash kode yang dipakai pada pengujian.
Keluaran: config/locked_dense.json
"""
import hashlib
import json
from datetime import date

from qe_lsa import config, dense


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


sel = json.loads((config.RESULTS_DIR / "18_dense_dev_selection.json").read_text(encoding="utf-8"))
key = sel["selected"]["model"]
spec = dense.CANDIDATES[key]
assert sel["candidates"][key]["revision"] == spec["revision"]
files = sorted(config.ROOT.glob("qe_lsa/*.py")) + [config.PARAPHRASE_PATH,
                                                   config.ROOT / "scripts" / "20_dense_test_retrieval.py"]
lock = {
    "locked_at": date.today().isoformat(),
    "source": f"results/18_dense_dev_selection.json (dev seed 1-3, {sel['n_units']} unit)",
    "model_key": key, **spec,
    "dev_criterion": sel["selected"]["criterion"],
    "batch_size": dense.BATCH_SIZE, "dtype": "float32", "embedding_environment_dev": sel["candidates"][key]["environment"],
    "test": {"seeds": config.SEEDS, "scenarios": ["TPL", "PARA"],
             "pairs": [["Dense", "Baseline"], ["LSA-QE", "Dense"], ["RM3", "Dense"]],
             "multiple_testing": "Holm (3 pasangan, keluarga terpisah dari tiga pasangan utama)",
             "rule": "p_Holm < 0,05 dan CI 95% tidak memuat 0"},
    "sha256": {str(p.relative_to(config.ROOT)).replace("\\", "/"): sha(p) for p in files},
}
out = config.ROOT / "config" / "locked_dense.json"
out.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
