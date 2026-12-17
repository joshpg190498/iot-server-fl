"""Update quality metrics (norm and cosine with the aggregated update)."""

import numpy as np
import pytest

from fl_edge.aggregation.quality import update_quality


def test_norm_and_cosine():
    g = [np.zeros((2, 2), np.float32), np.zeros(1, np.float32)]
    a = [np.ones((2, 2), np.float32), np.ones(1, np.float32)]          # moves +1 everywhere
    b = [-np.ones((2, 2), np.float32), -np.ones(1, np.float32)]        # moves -1 everywhere
    new = [np.full((2, 2), 0.5, np.float32), np.full(1, 0.5, np.float32)]  # aggregate goes +
    (na, ca), (nb, cb) = update_quality(g, [a, b], new)
    assert na == pytest.approx(np.sqrt(5)) and nb == pytest.approx(np.sqrt(5))
    assert ca == pytest.approx(1.0) and cb == pytest.approx(-1.0)


def test_no_change_gives_none_cosine():
    g = [np.ones(3, np.float32)]
    (n, c), = update_quality(g, [[np.ones(3, np.float32)]], g)
    assert n == 0.0 and c is None


def test_integer_arrays_are_ignored():
    g = [np.zeros(2, np.float32), np.array([5], np.int64)]
    w = [np.ones(2, np.float32), np.array([7], np.int64)]
    (n, c), = update_quality(g, [w], w)
    assert n == pytest.approx(np.sqrt(2)) and c == pytest.approx(1.0)
