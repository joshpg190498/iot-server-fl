"""Tests of the device baseline (calibration), pure Python.

    uv run pytest -v tests/test_baseline.py
"""

import pytest

from fl_edge.aggregation.baseline import Calibration, thermal_range, train_rate


def test_train_rate():
    assert train_rate(240, 100.0, 160.0) == pytest.approx(4.0)
    assert train_rate(None, 100.0, 160.0) is None
    assert train_rate(240, 160.0, 160.0) is None


def test_calibration_uses_the_median_per_device():
    cal = Calibration()
    for steps, cpu in ((240, 10.0), (300, 12.0), (180, 30.0)):  # 4, 5, 3 steps/s
        cal.add({"device_label": "NODE003", "steps_done": steps, "t_start": 0.0, "t_end": 60.0,
                 "cpu_psi": cpu, "mem_psi": None, "temp_max": 70.0})
    cal.add({"device_label": "NODE001", "steps_done": 625, "t_start": 0.0, "t_end": 50.0})
    b = cal.baselines()
    assert b["NODE003"].steps_per_sec == pytest.approx(4.0)
    assert b["NODE003"].cpu_psi == pytest.approx(12.0)
    assert b["NODE003"].mem_psi is None and b["NODE003"].rounds == 3
    assert b["NODE001"].steps_per_sec == pytest.approx(12.5)


def test_calibration_ignores_rows_without_device_or_timing():
    cal = Calibration()
    cal.add({"device_label": "", "steps_done": 100, "t_start": 0.0, "t_end": 10.0})
    cal.add({"device_label": "X", "steps_done": 100, "t_start": None, "t_end": 10.0})
    assert cal.baselines() == {}


def test_thermal_ranges():
    assert thermal_range("pi3bplus") == (55.0, 75.0)
    assert thermal_range("PI4") == (70.0, 85.0)
    assert thermal_range("") is None and thermal_range("unknown") is None
