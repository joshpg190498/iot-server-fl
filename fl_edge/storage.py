"""fl_edge.storage — object storage (S3 API) for the server side.

Same settings as iot-server-infra (.env): S3_ENDPOINT_URL (empty = AWS S3),
S3_REGION, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY and the bucket names.
Only the server uses it: devices never see S3, they download through the
artifact gateway (OT/IT separation).
"""

from __future__ import annotations

import hashlib
import io
import os
from typing import Optional

import numpy as np


def bucket(kind: str) -> str:
    """kind: models | datasets | runs | mlflow"""
    defaults = {"models": "fedsbc-models", "datasets": "fedsbc-datasets",
                "runs": "fedsbc-runs", "mlflow": "fedsbc-mlflow"}
    return os.getenv(f"S3_BUCKET_{kind.upper()}", defaults[kind])


def client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("S3_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID") or None,
        aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY") or None,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def npz_bytes(**arrays: np.ndarray) -> bytes:
    """Arrays -> .npz bytes. Not compressed: same bytes for the same arrays,
    so the sha256 identifies the content."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put(kind: str, key: str, data: bytes, s3=None) -> str:
    """Upload and return the sha256 of the content."""
    (s3 or client()).put_object(Bucket=bucket(kind), Key=key, Body=data)
    return sha256(data)


def get(kind: str, key: str, s3=None) -> bytes:
    return (s3 or client()).get_object(Bucket=bucket(kind), Key=key)["Body"].read()


def exists(kind: str, key: str, s3=None) -> bool:
    try:
        (s3 or client()).head_object(Bucket=bucket(kind), Key=key)
        return True
    except Exception:  # noqa: BLE001 - any error means "not usable"
        return False


def configured() -> bool:
    """True if S3 settings are present (Garage endpoint or AWS keys)."""
    return bool(os.getenv("S3_ENDPOINT_URL") or os.getenv("S3_ACCESS_KEY_ID"))


def cache_dir(sub: str = "") -> str:
    path = os.path.join(os.getenv("FEDSBC_DATA_CACHE", "data/cache"), sub)
    os.makedirs(path, exist_ok=True)
    return path


def load_npz(data: bytes) -> dict:
    with np.load(io.BytesIO(data)) as npz:
        return {k: npz[k] for k in npz.files}


def read_cached(kind: str, key: str, expected_sha: Optional[str] = None) -> bytes:
    """Object from the local cache, or from S3 (then cached)."""
    path = os.path.join(cache_dir(kind), key)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        if expected_sha is None or sha256(data) == expected_sha:
            return data
    data = get(kind, key)
    if expected_sha and sha256(data) != expected_sha:
        raise ValueError(f"{kind}/{key}: sha256 no coincide con el esperado")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data
