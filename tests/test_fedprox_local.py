"""FedProx local training (needs TensorFlow; runs in the Docker image).

    uv run pytest -v tests/test_fedprox_local.py
"""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from fl_edge.task import build_model, train_local  # noqa: E402


def _distance(model, global_w):
    return float(sum(np.sum((w - g) ** 2) for w, g in zip(model.get_weights(), global_w)))


def _data(n=256, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 28, 28, 1), dtype=np.float32), rng.integers(0, 10, n)


def test_proximal_term_keeps_weights_closer_to_the_global_model():
    data = _data()
    plain = build_model("fashion_mnist", lr=0.05)
    global_w = plain.get_weights()
    tf.keras.utils.set_random_seed(1)
    _, m_plain = train_local(plain, data, epochs=2, batch_size=32, lr=0.05, proximal_mu=0.0)

    prox = build_model("fashion_mnist", lr=0.05)
    prox.set_weights(global_w)
    tf.keras.utils.set_random_seed(1)
    _, m_prox = train_local(prox, data, epochs=2, batch_size=32, lr=0.05, proximal_mu=10.0)

    assert m_prox["steps_done"] == m_plain["steps_done"] == 16  # 2 epochs x 256/32
    assert m_prox["steps_planned"] == 16
    assert _distance(prox, global_w) < _distance(plain, global_w)
    assert 0.0 <= m_prox["train_accuracy"] <= 1.0 and m_prox["train_loss"] > 0


def test_proximal_training_respects_the_time_budget():
    data = _data(n=4096)
    model = build_model("fashion_mnist")
    _, m = train_local(model, data, epochs=5, batch_size=32, proximal_mu=0.01, time_budget_s=0.5)
    assert 0 < m["steps_done"] < m["steps_planned"]
