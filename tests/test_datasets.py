"""Step A3: Kaggle HAR conversion, split by person, per-run partitions, device fetch.

Kaggle is not reached here: the CSVs below copy the layout of the Kaggle dataset
uciml/human-activity-recognition-with-smartphones (train.csv / test.csv with 561
feature columns, 'subject' and 'Activity')."""

from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np
import pytest

from fl_edge import storage
from fl_edge.datasets import har, registry
from fl_edge.datasets.partition import dirichlet_indices, make_run_partitions

ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def _write_kaggle_csv(path, subjects, per_subject=12, seed=0):
    rng = np.random.default_rng(seed)
    header = [f"tBodyAcc-feature-{i}" for i in range(har.NUM_FEATURES)] + ["subject", "Activity"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for s in subjects:
            for i in range(per_subject):
                row = rng.uniform(-1, 1, har.NUM_FEATURES).round(5).tolist()
                w.writerow(row + [s, ACTIVITIES[i % 6]])


@pytest.fixture()
def kaggle_folder(tmp_path, monkeypatch):
    folder = tmp_path / "kaggle"
    folder.mkdir()
    _write_kaggle_csv(folder / "train.csv", [1, 3, 5, 6, 7, 8, 11, 14, 15, 16], seed=1)
    _write_kaggle_csv(folder / "test.csv", [2, 4, 9, 10], seed=2)
    monkeypatch.setenv("FEDSBC_DATA_CACHE", str(tmp_path / "cache"))
    return str(folder)


def test_kaggle_csv_is_converted_with_uci_class_order(kaggle_folder):
    out = har.convert(kaggle_folder)
    x, y, g = out["train"]
    assert x.shape == (120, 561) and x.dtype == np.float32
    assert sorted(np.unique(y).tolist()) == list(range(6))
    assert y[0] == 0 and y[5] == 5          # WALKING -> 0, LAYING -> 5 (UCI order)
    assert set(np.unique(g)).isdisjoint(set(np.unique(out["test"][2])))


def test_prepare_splits_by_person_and_load_reads_the_cache(kaggle_folder):
    b = registry.prepare("har", local=kaggle_folder, upload=False)
    val_people = set(b.meta["split"]["val_groups"])
    assert len(val_people) == 3
    assert val_people.isdisjoint(set(np.unique(b.train[2])))     # no person in two sets
    assert len(b.train[1]) + len(b.val[1]) == 120 and len(b.test[1]) == 48
    assert b.meta["source"]["type"] == "local"
    assert b.meta["source"]["handle"] == "uciml/human-activity-recognition-with-smartphones"
    # Same seed -> same validation persons (every run uses the same validation set)
    again = registry.prepare("har", local=kaggle_folder, upload=False)
    assert again.meta["split"]["val_groups"] == b.meta["split"]["val_groups"]
    assert again.meta["sha256"] == b.meta["sha256"]               # deterministic files
    loaded = registry.load("har")
    assert np.array_equal(loaded.val[0], b.val[0]) and loaded.meta["sha256"] == b.meta["sha256"]


def test_load_without_prepare_explains_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FEDSBC_DATA_CACHE", str(tmp_path / "empty"))
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://127.0.0.1:1")
    with pytest.raises(RuntimeError, match="fl_edge.datasets.prepare har"):
        registry.load("har")


def test_dirichlet_partition_is_deterministic_non_iid_and_complete():
    y = np.repeat(np.arange(6), 1000)
    a = dirichlet_indices(y, 4, alpha=0.5, seed=11)
    b = dirichlet_indices(y, 4, alpha=0.5, seed=11)
    c = dirichlet_indices(y, 4, alpha=0.5, seed=12)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    assert not all(np.array_equal(p, q) for p, q in zip(a, c))
    assert sorted(np.concatenate(a).tolist()) == list(range(len(y)))   # each sample once
    assert min(len(p) for p in a) >= 64
    shares = np.array([np.bincount(y[p], minlength=6) / len(p) for p in a])
    assert shares.std(axis=0).mean() > 0.05                            # really non-IID
    iid = dirichlet_indices(y, 4, alpha=0.0, seed=11)
    assert max(len(p) for p in iid) - min(len(p) for p in iid) <= 1


def test_run_partitions_have_key_hash_and_class_counts():
    x = np.random.default_rng(0).normal(size=(600, 561)).astype(np.float32)
    y = np.repeat(np.arange(6), 100)
    parts = make_run_partitions(x, y, ["NODE001", "NODE003"], 0.5, 3, "run-x", 6, upload=False)
    assert list(parts) == ["NODE001", "NODE003"]
    assert parts["NODE001"]["key"] == "runs/run-x/NODE001/train.npz"
    assert sum(p["samples"] for p in parts.values()) == 600
    assert sum(sum(p["class_counts"]) for p in parts.values()) == 600
    assert len(parts["NODE001"]["sha256"]) == 64


def test_device_fetch_uses_cache_and_checks_hash(tmp_path, monkeypatch):
    from fl_edge import fetch

    data = storage.npz_bytes(x=np.ones((3, 561), np.float32), y=np.zeros(3, np.int64))
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setenv("FEDSBC_DATA_CACHE", str(tmp_path))
    (tmp_path / f"{sha}.npz").write_bytes(data)
    assert fetch.fetch_dataset("runs/r/NODE001/train.npz", sha) == str(tmp_path / f"{sha}.npz")
    # Not cached and no https gateway configured: clear error, nothing downloaded
    monkeypatch.setenv("SERVER_HTTP_BASE", "http://192.168.1.41:8443")
    with pytest.raises(RuntimeError, match="https"):
        fetch.fetch_dataset("runs/r/NODE001/train.npz", "0" * 64)


def test_meta_json_is_valid_and_cites_the_kaggle_dataset(kaggle_folder):
    registry.prepare("har", local=kaggle_folder, upload=False)
    path = os.path.join(storage.cache_dir("datasets"), "har/v1/meta.json")
    meta = json.load(open(path))
    assert registry.SPECS["har"].kaggle == "uciml/human-activity-recognition-with-smartphones"
    assert meta["classes"] == ACTIVITIES and meta["input_shape"] == [561]
    assert "10.24432/C54S4K" in meta["citation"]
