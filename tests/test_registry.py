"""Step B1: model registry (S3 + MODEL_VERSION + life cycle).

    uv run pytest -v tests/test_registry.py
    # with a test database (migrations 001, 002, 010 and 013 applied):
    PG_TEST_URL=postgresql://user:pass@localhost:5432/db uv run pytest -v tests/test_registry.py
"""

from __future__ import annotations

import json
import os

import pytest

from fl_edge.registry import models as reg

NAME = "pytest-har"


class FakeStore:
    """In-memory models bucket."""

    def __init__(self, fail_on: str | None = None):
        self.objects: dict[str, bytes] = {}
        self.fail_on = fail_on

    def put(self, key, data, content_type):
        if self.fail_on and key.endswith(self.fail_on):
            raise RuntimeError("S3 caído")
        self.objects[key] = data

    def delete(self, key):
        self.objects.pop(key, None)


def test_validate_model_name_and_keys():
    reg.validate_model_name("har-mlp")
    reg.validate_model_name("cifar10_v2.small")
    for bad in ["HAR MLP", "../etc", "a/b", "", "-x"]:
        with pytest.raises(ValueError):
            reg.validate_model_name(bad)
    assert reg.artifact_key("har-mlp", 3) == "har-mlp/3/model.tflite"
    assert reg.artifact_key("har-mlp", 3, reg.CARD_NAME) == "har-mlp/3/model.json"


def test_quality_gate():
    assert reg.quality_gate({"test_accuracy": 0.93}, None, 0.85, 0.01)[0] == "approved"
    assert reg.quality_gate({"test_accuracy": 0.80}, None, 0.85, 0.01)[0] == "candidate"
    assert reg.quality_gate({}, None, 0.85, 0.01)[0] == "candidate"
    # not worse than the published version by more than max_drop
    assert reg.quality_gate({"test_accuracy": 0.925}, {"test_accuracy": 0.93}, 0.85, 0.01)[0] == "approved"
    status, why = reg.quality_gate({"test_accuracy": 0.90}, {"test_accuracy": 0.93}, 0.85, 0.01)
    assert status == "candidate" and "empeora" in why


def test_gate_settings_from_env(monkeypatch):
    monkeypatch.setenv("REGISTRY_MIN_ACCURACY", "0.9")
    monkeypatch.delenv("REGISTRY_MAX_DROP", raising=False)
    assert reg.gate_settings() == (0.9, reg.DEFAULT_MAX_DROP)


def test_try_register_never_raises(tmp_path):
    logs = []
    assert reg.try_register_version(NAME, tmp_path / "nope.tflite", log=logs.append) is None
    f = tmp_path / "m.tflite"
    f.write_bytes(b"x")
    assert reg.try_register_version(NAME, f, db_url="postgresql://x:y@127.0.0.1:1/z",
                                    store=FakeStore(), log=logs.append) is None
    assert "no se pudo registrar" in logs[-1]


# ------------------------------------------------------------- with Postgres

@pytest.fixture
def db():
    url = os.getenv("PG_TEST_URL")
    if not url:
        pytest.skip("PG_TEST_URL not set")
    import psycopg

    def clean():
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("DELETE FROM MODEL WHERE NAME = %s", (NAME,))
    clean()
    yield url
    clean()


def _files(tmp_path, tag=b"1"):
    t = tmp_path / f"m{tag.decode()}.tflite"
    k = tmp_path / f"m{tag.decode()}.keras"
    t.write_bytes(b"tflite " + tag)
    k.write_bytes(b"keras " + tag)
    return t, k


def test_register_uploads_and_gates(db, tmp_path):
    store = FakeStore()
    t, k = _files(tmp_path)
    info = reg.register_version(db, NAME, t, k, metrics={"test_accuracy": 0.93}, num_params=80582,
                                card={"labels": ["WALKING", "SITTING"], "lineage": {"strategy": "fedavg"}},
                                run_id="run-1", mlflow_run_id="ml-1", store=store, gate=(0.85, 0.01))
    assert info["version"] == 1 and info["status"] == "approved"
    assert set(store.objects) == {f"{NAME}/1/model.tflite", f"{NAME}/1/model.keras", f"{NAME}/1/model.json"}
    card = json.loads(store.objects[f"{NAME}/1/model.json"])
    assert card["labels"] == ["WALKING", "SITTING"]
    assert card["lineage"] == {"run_id": "run-1", "mlflow_run_id": "ml-1", "strategy": "fedavg"}
    assert card["files"]["tflite"]["sha256"] == reg.sha256_file(t)
    row = reg.show_version(db, NAME, 1)
    assert row["path_tflite"] == f"{NAME}/1/model.tflite" and row["storage"] == "s3"
    assert row["run_id"] == "run-1" and row["size_bytes"] == len(t.read_bytes())
    assert [e["to"] for e in row["events"]] == ["approved"]

    # below the minimum: candidate
    t2, _ = _files(tmp_path, b"2")
    info2 = reg.register_version(db, NAME, t2, metrics={"test_accuracy": 0.70}, store=store, gate=(0.85, 0.01))
    assert info2["version"] == 2 and info2["status"] == "candidate"


def test_failed_upload_leaves_nothing(db, tmp_path):
    store = FakeStore(fail_on="model.json")
    t, k = _files(tmp_path)
    with pytest.raises(RuntimeError):
        reg.register_version(db, NAME, t, k, metrics={"test_accuracy": 0.9}, store=store, gate=(0, 0.01))
    assert store.objects == {}
    assert reg.list_versions(db, NAME) == []


def test_life_cycle(db, tmp_path):
    store = FakeStore()
    for tag in (b"1", b"2"):
        t, _ = _files(tmp_path, tag)
        reg.register_version(db, NAME, t, metrics={"test_accuracy": 0.93}, store=store, gate=(0.85, 0.01))
    reg.set_status(db, NAME, 1, "published")
    res = reg.set_status(db, NAME, 2, "published", reason="mejor recall")
    assert res["previous_published"] == 1
    status = {r["version"]: r["status"] for r in reg.list_versions(db, NAME)}
    assert status == {1: "approved", 2: "published"}

    # the gate now compares with the published version (0.93)
    t3, _ = _files(tmp_path, b"3")
    assert reg.register_version(db, NAME, t3, metrics={"test_accuracy": 0.90},
                                store=store, gate=(0.85, 0.01))["status"] == "candidate"
    with pytest.raises(ValueError):                     # candidate cannot be published
        reg.set_status(db, NAME, 3, "published")
    reg.set_status(db, NAME, 2, "archived")
    with pytest.raises(LookupError):
        reg.set_status(db, NAME, 99, "approved")
    events = [(e["from"], e["to"]) for e in reg.show_version(db, NAME, 2)["events"]]
    assert events == [(None, "approved"), ("approved", "published"), ("published", "archived")]


def test_local_versions_cannot_come_back(db):
    import psycopg

    with psycopg.connect(db, autocommit=True) as c:
        mid = c.execute("INSERT INTO MODEL (NAME) VALUES (%s) RETURNING ID", (NAME,)).fetchone()[0]
        c.execute("""INSERT INTO MODEL_VERSION (ID_MODEL, VERSION, PATH_TFLITE, STORAGE, STATUS)
                     VALUES (%s, 1, 'x/1/model.tflite', 'local', 'archived')""", (mid,))
    with pytest.raises(ValueError, match="disco local"):
        reg.set_status(db, NAME, 1, "approved")


def test_cli_list_and_publish(db, tmp_path, capsys):
    t, _ = _files(tmp_path)
    reg.register_version(db, NAME, t, metrics={"test_accuracy": 0.95}, store=FakeStore(), gate=(0.85, 0.01))
    assert reg._main(["--db-url", db, "list", "--model", NAME]) == 0
    assert "approved" in capsys.readouterr().out
    assert reg._main(["--db-url", db, "publish", "--model", NAME, "--version", "1"]) == 0
    assert "approved -> published" in capsys.readouterr().out
    assert reg._main(["--db-url", db, "publish", "--model", NAME, "--version", "1"]) == 1


def test_s3_store_layout(monkeypatch):
    """S3Store writes to the models bucket (moto: S3 API in memory)."""
    moto = pytest.importorskip("moto")
    import boto3

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("S3_BUCKET_MODELS", "fedsbc-models")
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="fedsbc-models")
        store = reg.S3Store(s3)
        store.put("har-mlp/1/model.tflite", b"abc", "application/octet-stream")
        obj = s3.get_object(Bucket="fedsbc-models", Key="har-mlp/1/model.tflite")
        assert obj["Body"].read() == b"abc"
        store.delete("har-mlp/1/model.tflite")
        assert s3.list_objects_v2(Bucket="fedsbc-models").get("KeyCount") == 0
