"""Tests of the FedNova aggregation (pure NumPy).

    uv run pytest -v tests/test_fednova.py
"""

import numpy as np
import pytest

from fl_edge.aggregation.fednova import fednova_aggregate, momentum_norm


def test_momentum_norm():
    assert momentum_norm(10, 0.0) == 10.0
    assert momentum_norm(0, 0.9) == 0.0
    # rho = 0.9, tau = 1: a = (1 - 0.9*0.1/0.1)/0.1 = 1 (one step moves exactly lr*g)
    assert momentum_norm(1, 0.9) == pytest.approx(1.0)
    # With momentum, more steps move further than tau (velocity accumulates)
    assert momentum_norm(100, 0.9) > 100
    with pytest.raises(ValueError):
        momentum_norm(10, 1.0)


def test_equal_steps_is_the_weighted_average():
    g = [np.zeros((2, 2), np.float32), np.zeros(3, np.float32)]
    l1 = [np.full((2, 2), 1.0, np.float32), np.full(3, 1.0, np.float32)]
    l2 = [np.full((2, 2), 4.0, np.float32), np.full(3, 4.0, np.float32)]
    new = fednova_aggregate(g, [l1, l2], omegas=[300, 100], taus=[50, 50], rho=0.9)
    np.testing.assert_allclose(new[0], 0.75 * 1.0 + 0.25 * 4.0, rtol=1e-6)
    np.testing.assert_allclose(new[1], 0.75 * 1.0 + 0.25 * 4.0, rtol=1e-6)


def test_more_steps_do_not_dominate():
    # Node A did 400 steps of +0.01 (update +4); node C did 100 steps of -0.01 (update -1).
    # Both pull with the same strength per step, so FedNova cancels them: 0.
    # FedAvg (equal data) would give (4 - 1) / 2 = 1.5, dominated by the node that
    # simply trained longer.
    g = [np.zeros(1)]
    a = [np.array([4.0])]
    c = [np.array([-1.0])]
    new = fednova_aggregate(g, [a, c], omegas=[1, 1], taus=[400, 100], rho=0.0)
    np.testing.assert_allclose(new[0], [0.0], atol=1e-12)
    # Same direction: per-step update 0.01 for both, tau_eff = 250 -> 2.5
    b = [np.array([1.0])]
    new = fednova_aggregate(g, [a, b], omegas=[1, 1], taus=[400, 100], rho=0.0)
    np.testing.assert_allclose(new[0], [2.5])


def test_health_weights_only_change_p():
    g = [np.zeros(1)]
    a, b = [np.array([1.0])], [np.array([-1.0])]
    neutral = fednova_aggregate(g, [a, b], omegas=[1, 1], taus=[100, 100], rho=0.0)
    healthy_a = fednova_aggregate(g, [a, b], omegas=[1.0, 0.5], taus=[100, 100], rho=0.0)
    assert neutral[0][0] == pytest.approx(0.0)
    assert healthy_a[0][0] > 0  # node b (less healthy) pulls less


def test_nodes_without_steps_are_left_out_and_dtype_is_kept():
    g = [np.zeros(2, np.float32), np.array([7], np.int64)]
    l1 = [np.ones(2, np.float32), np.array([9], np.int64)]
    l2 = [np.full(2, 100.0, np.float32), np.array([9], np.int64)]
    new = fednova_aggregate(g, [l1, l2], omegas=[1, 1], taus=[10, 0], rho=0.9)
    np.testing.assert_allclose(new[0], [1.0, 1.0], rtol=1e-6)
    assert new[0].dtype == np.float32 and new[1].tolist() == [7]
    with pytest.raises(ValueError):
        fednova_aggregate(g, [l1, l2], omegas=[1, 1], taus=[0, 0])
