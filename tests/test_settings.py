"""Tests of the platform settings (run config > .env > default).

    uv run pytest -v tests/test_settings.py
"""

from fl_edge import settings


def test_default_when_nothing_is_set(monkeypatch):
    monkeypatch.delenv("FL_CALIBRATION_ROUNDS", raising=False)
    assert settings.get({"calibration-rounds": ""}, "calibration-rounds") == 1


def test_env_when_pyproject_value_is_empty(monkeypatch):
    monkeypatch.setenv("FL_CALIBRATION_ROUNDS", "2")
    monkeypatch.setenv("FL_TELEMETRY_MAX_AGE_S", "90")
    monkeypatch.setenv("FL_REUSE_BASELINE", "true")
    run = {"calibration-rounds": "", "telemetry-max-age-s": "", "reuse-baseline": ""}
    assert settings.get(run, "calibration-rounds") == 2
    assert settings.get(run, "telemetry-max-age-s") == 90.0
    assert settings.get(run, "reuse-baseline") is True


def test_run_config_wins_over_env(monkeypatch):
    monkeypatch.setenv("FL_GAMMA", "0")
    assert settings.get({"gamma": 1.0}, "gamma") == 1.0


def test_describe_shows_the_origin(monkeypatch):
    monkeypatch.setenv("FL_LAMBDA", "3.0")
    text = settings.describe({"gamma": 1.0, "lambda": ""})
    assert "gamma" in text and "(run-config)" in text
    assert "lambda" in text and "(.env)" in text
