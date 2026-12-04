import numpy as np

from qe_lsa import dense


def test_rank_orders_by_cosine_and_breaks_ties_by_id():
    cids = ["D001:P0001:C000", "D001:P0001:C001", "D001:P0002:C000"]
    mat = np.array([[1.0, 0.0], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32)
    q = np.array([1.0, 0.0], dtype=np.float32)
    ranked, scores = dense.rank(cids, mat, q)
    assert ranked == ["D001:P0001:C000", "D001:P0002:C000", "D001:P0001:C001"]
    assert np.allclose(scores, [1.0, 1.0, 0.6])


def test_candidates_are_pinned_encoders():
    for spec in dense.CANDIDATES.values():
        assert len(spec["revision"]) == 40
    assert list(dense.CANDIDATES) == ["e5-base", "e5-large", "bge-m3"]
