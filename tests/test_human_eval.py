"""Uji Krippendorff's alpha pada scripts/31_human_eval_analysis.py."""
import importlib.util
from itertools import permutations

import pytest

from qe_lsa import config

_spec = importlib.util.spec_from_file_location("human_eval", config.ROOT / "scripts" / "31_human_eval_analysis.py")
he = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(he)


def test_nominal_contoh_krippendorff():
    a = [0, 1, 0, 0, 0, 0, 0, 0, 1, 0]
    b = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    assert he.krippendorff(a, b, [0, 1], ordinal=False) == pytest.approx(0.095, abs=1e-3)


def test_ordinal_sama_dengan_definisi_pasangan():
    a, b = [1, 2, 3, 3, 5, 4, 2], [1, 3, 3, 4, 5, 5, 1]
    pooled = a + b

    def d2(x, y):
        lo, hi = min(x, y), max(x, y)
        return (sum(lo <= v <= hi for v in pooled) - (pooled.count(lo) + pooled.count(hi)) / 2) ** 2 if x != y else 0
    observed = sum(d2(x, y) for x, y in zip(a, b)) / len(a)
    pairs = list(permutations(range(len(pooled)), 2))
    expected = sum(d2(pooled[i], pooled[j]) for i, j in pairs) / len(pairs)
    assert he.krippendorff(a, b, [1, 2, 3, 4, 5]) == pytest.approx(1 - observed / expected)


def test_sepakat_penuh():
    assert he.krippendorff([1, 3, 5], [1, 3, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
