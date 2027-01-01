"""Model registry (step B1): MODEL / MODEL_VERSION in Postgres + artifacts in S3.

Postgres is THE registry of the platform (the artifact gateway, the model manager and
the web read it). MLflow only tracks experiments: the model is attached to its MLflow
run and MODEL_VERSION keeps the link (MLFLOW_RUN_ID).

Every version is stored in the models bucket (S3_BUCKET_MODELS, default fedsbc-models)
with a fixed layout. PATH_TFLITE is the object key, the same path the artifact gateway
serves to a device that has the version assigned in DEVICE_MODEL:

    <model_name>/<version>/model.tflite     what the device runs
    <model_name>/<version>/model.keras      to retrain or convert (optional)
    <model_name>/<version>/model.json       model card (input, labels, lineage, metrics)

Life cycle (MODEL_VERSION.STATUS, every change in MODEL_VERSION_EVENT):

    candidate -> approved -> published -> archived
    - register: approved by itself if it passes the quality gate
      (REGISTRY_MIN_ACCURACY and no drop > REGISTRY_MAX_DROP against the published one),
      otherwise candidate (manual review).
    - publish: always a human decision; at most one published version per model (the
      previous one goes back to approved, ready for a rollback).
    - deploying to devices is another step (DEVICE_MODEL, model-deployment service).

CLI (inside the SuperLink container):

    uv run python -m fl_edge.registry.models register --model har-mlp --tflite checkpoints/global_r20.tflite
    uv run python -m fl_edge.registry.models list [--model har-mlp]
    uv run python -m fl_edge.registry.models show    --model har-mlp --version 3
    uv run python -m fl_edge.registry.models approve --model har-mlp --version 3 --reason "..."
    uv run python -m fl_edge.registry.models publish --model har-mlp --version 3
    uv run python -m fl_edge.registry.models archive --model har-mlp --version 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

# Same rules as the model manager (Go) and the device: the model name ends up as a
# folder on the Raspberry Pi.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TFLITE_NAME = "model.tflite"
KERAS_NAME = "model.keras"
CARD_NAME = "model.json"

STATUSES = ("candidate", "approved", "published", "archived")
# Changes a person can ask for. "published -> approved" only happens by itself, when
# another version of the same model is published.
TRANSITIONS = {
    "candidate": {"approved", "archived"},
    "approved": {"published", "archived"},
    "published": {"archived"},
    "archived": {"approved"},          # bring an old version back (rollback)
}
ACCURACY_KEY = "test_accuracy"         # metric used by the quality gate

# Defaults of the quality gate; production values go in .env
DEFAULT_MIN_ACCURACY = 0.0             # no minimum
DEFAULT_MAX_DROP = 0.01                # at most 1 point below the published version


# ---------------------------------------------------------------------- helpers

def validate_model_name(name: str) -> None:
    if not MODEL_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"Nombre de modelo inválido {name!r}: use letras, números, '.', '_' o '-' "
            "(máx. 64), sin espacios; se usa como carpeta en el dispositivo."
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def artifact_key(name: str, version: int, filename: str = TFLITE_NAME) -> str:
    """Object key in the models bucket (always '/', also on Windows)."""
    return f"{name}/{version}/{filename}"


# Old name, kept for the callers of the first registry
relative_artifact_path = artifact_key


def db_url_from_env() -> str:
    """DATABASE_URL, or built from the same POSTGRES_* variables as the other services."""
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    user = quote(os.getenv("POSTGRES_USER", "postgres-sbc-pms"), safe="")
    pwd = quote(os.getenv("POSTGRES_PASSWORD", "postgres-sbc-pms"), safe="")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "db_sbc_pms")
    return f"postgresql://{user}:{pwd}@{host}:{port}/{db}"


def gate_settings() -> Tuple[float, float]:
    """(min accuracy, max drop) from .env (REGISTRY_MIN_ACCURACY, REGISTRY_MAX_DROP)."""
    def num(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, "") or default)
        except ValueError:
            return default
    return num("REGISTRY_MIN_ACCURACY", DEFAULT_MIN_ACCURACY), num("REGISTRY_MAX_DROP", DEFAULT_MAX_DROP)


def quality_gate(metrics: Optional[Dict[str, Any]], published: Optional[Dict[str, Any]],
                 min_accuracy: float, max_drop: float) -> Tuple[str, str]:
    """Initial status of a new version and why. published = metrics of the published one."""
    acc = (metrics or {}).get(ACCURACY_KEY)
    if not isinstance(acc, (int, float)):
        return "candidate", f"sin {ACCURACY_KEY}: requiere revisión manual"
    if acc < min_accuracy:
        return "candidate", f"{ACCURACY_KEY} {acc:.4f} < mínimo {min_accuracy:.4f}"
    ref = (published or {}).get(ACCURACY_KEY)
    if isinstance(ref, (int, float)) and acc < ref - max_drop:
        return "candidate", f"{ACCURACY_KEY} {acc:.4f} empeora frente a la publicada ({ref:.4f})"
    why = f"{ACCURACY_KEY} {acc:.4f} ≥ mínimo {min_accuracy:.4f}"
    if isinstance(ref, (int, float)):
        why += f" y no empeora frente a la publicada ({ref:.4f})"
    return "approved", why


def tflite_io(path: str | Path) -> Optional[Dict[str, Any]]:
    """Input and output tensors of the .tflite, read from the file itself (what the
    device will see). None if TensorFlow is not available."""
    try:
        import tensorflow as tf

        interp = tf.lite.Interpreter(model_path=str(path))
        def desc(d):
            return {"name": d["name"], "shape": [int(v) for v in d["shape"]], "dtype": d["dtype"].__name__}
        return {"inputs": [desc(d) for d in interp.get_input_details()],
                "outputs": [desc(d) for d in interp.get_output_details()]}
    except Exception:  # noqa: BLE001 - the card is still useful without it
        return None


def build_card(model_name: str, version: int, files: Dict[str, Dict[str, Any]],
               metrics: Optional[Dict[str, Any]], num_params: Optional[int],
               task_type: Optional[str], extra: Optional[Dict[str, Any]],
               io: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Model card: immutable description of one version (stored in S3 and in CARD)."""
    card: Dict[str, Any] = {
        "schema": "fedsbc-model-card/1",
        "model": model_name,
        "version": version,
        "task_type": task_type,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
        "num_params": num_params,
        "io": io,
        "metrics": metrics or {},
    }
    for k, v in (extra or {}).items():       # labels, dataset, lineage, framework...
        card.setdefault(k, v)
    return card


# ------------------------------------------------------------------ artifact store

class S3Store:
    """Models bucket through the S3 API (Garage on premise, AWS S3 in the cloud)."""

    def __init__(self, s3=None):
        from fl_edge import storage

        self.s3 = s3 or storage.client()
        self.bucket = storage.bucket("models")

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=key)


# ------------------------------------------------------------------- register

def register_version(
    db_url: str,
    model_name: str,
    tflite_path: str | Path,
    keras_path: str | Path | None = None,
    metrics: Optional[Dict[str, Any]] = None,
    num_params: Optional[int] = None,
    description: Optional[str] = None,
    task_type: Optional[str] = None,
    card: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    store=None,
    gate: Optional[Tuple[float, float]] = None,
    actor: str = "fl-server",
) -> Dict[str, Any]:
    """Register a new version: upload the files to S3, write MODEL_VERSION and apply
    the quality gate. The version is MAX(VERSION)+1 with the MODEL row locked, so two
    registrations at the same time do not collide. On any error the uploaded objects
    are deleted (no orphan files)."""
    import psycopg

    validate_model_name(model_name)
    tflite_path = Path(tflite_path)
    if not tflite_path.is_file():
        raise FileNotFoundError(f"No existe el .tflite: {tflite_path}")
    if keras_path is not None and not Path(keras_path).is_file():
        raise FileNotFoundError(f"No existe el .keras: {keras_path}")

    tflite = tflite_path.read_bytes()
    keras = Path(keras_path).read_bytes() if keras_path is not None else None
    sha = sha256_bytes(tflite)
    store = store if store is not None else S3Store()
    min_acc, max_drop = gate if gate is not None else gate_settings()
    io = tflite_io(tflite_path)
    uploaded: List[str] = []

    with psycopg.connect(db_url, connect_timeout=5) as conn:
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO MODEL (NAME, DESCRIPTION, TASK_TYPE) VALUES (%s, %s, %s)
                       ON CONFLICT (NAME) DO UPDATE SET
                           DESCRIPTION = COALESCE(EXCLUDED.DESCRIPTION, MODEL.DESCRIPTION),
                           TASK_TYPE   = COALESCE(EXCLUDED.TASK_TYPE, MODEL.TASK_TYPE)
                       RETURNING ID""",
                    (model_name, description, task_type))
                id_model = cur.fetchone()[0]
                cur.execute("SELECT ID FROM MODEL WHERE ID = %s FOR UPDATE", (id_model,))
                cur.execute("SELECT COALESCE(MAX(VERSION), 0) + 1 FROM MODEL_VERSION WHERE ID_MODEL = %s",
                            (id_model,))
                version = cur.fetchone()[0]
                cur.execute("SELECT VERSION, METRICS FROM MODEL_VERSION WHERE ID_MODEL = %s AND STATUS = 'published'",
                            (id_model,))
                pub = cur.fetchone()
                status, reason = quality_gate(metrics, pub[1] if pub else None, min_acc, max_drop)

                keys = {"tflite": artifact_key(model_name, version, TFLITE_NAME),
                        "card": artifact_key(model_name, version, CARD_NAME)}
                files = {"tflite": {"key": keys["tflite"], "sha256": sha, "size_bytes": len(tflite)}}
                if keras is not None:
                    keys["keras"] = artifact_key(model_name, version, KERAS_NAME)
                    files["keras"] = {"key": keys["keras"], "sha256": sha256_bytes(keras),
                                      "size_bytes": len(keras)}
                lineage = {"run_id": run_id, "mlflow_run_id": mlflow_run_id}
                doc = build_card(model_name, version, files, metrics, num_params, task_type,
                                 {**(card or {}), "lineage": {**lineage, **(card or {}).get("lineage", {})}},
                                 io)
                card_bytes = json.dumps(doc, indent=2, ensure_ascii=False, default=str).encode("utf-8")

                store.put(keys["tflite"], tflite, "application/octet-stream")
                uploaded.append(keys["tflite"])
                if keras is not None:
                    store.put(keys["keras"], keras, "application/octet-stream")
                    uploaded.append(keys["keras"])
                store.put(keys["card"], card_bytes, "application/json")
                uploaded.append(keys["card"])

                cur.execute(
                    """INSERT INTO MODEL_VERSION
                           (ID_MODEL, VERSION, PATH_KERAS, PATH_TFLITE, PATH_CARD, SHA256, SIZE_BYTES,
                            NUM_PARAMS, METRICS, CARD, STORAGE, STATUS, STATUS_REASON,
                            STATUS_CHANGED_AT_UTC, RUN_ID, MLFLOW_RUN_ID)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 's3', %s, %s,
                               (NOW() AT TIME ZONE 'UTC'), %s, %s)
                       RETURNING ID""",
                    (id_model, version, keys.get("keras"), keys["tflite"], keys["card"], sha, len(tflite),
                     num_params, json.dumps(metrics, default=str) if metrics is not None else None,
                     card_bytes.decode("utf-8"), status, reason, run_id, mlflow_run_id))
                id_version = cur.fetchone()[0]
                _event(cur, id_version, None, status, reason, actor)
        except Exception:
            for key in uploaded:
                try:
                    store.delete(key)
                except Exception:  # noqa: BLE001 - keep the original error
                    pass
            raise

    return {"id_model": id_model, "id_model_version": id_version, "version": version, "sha256": sha,
            "path_tflite": keys["tflite"], "path_keras": keys.get("keras"), "path_card": keys["card"],
            "status": status, "reason": reason}


def try_register_version(
    model_name: str,
    tflite_path: str | Path | None,
    keras_path: str | Path | None = None,
    metrics: Optional[Dict[str, Any]] = None,
    num_params: Optional[int] = None,
    task_type: Optional[str] = "classification",
    card: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    db_url: Optional[str] = None,
    store=None,
    log=print,
) -> Optional[Dict[str, Any]]:
    """register_version for the end of an FL run: it NEVER raises (the training already
    finished well). Returns the registered info, or None with a clear warning."""
    if not tflite_path or not Path(tflite_path).is_file():
        log(f"[registry] AVISO: no hay .tflite final para registrar ({tflite_path}); se omite el registro")
        return None
    if keras_path is not None and not Path(keras_path).is_file():
        keras_path = None                 # the .keras is optional
    try:
        info = register_version(db_url=db_url or db_url_from_env(), model_name=model_name,
                                tflite_path=tflite_path, keras_path=keras_path, metrics=metrics,
                                num_params=num_params, task_type=task_type, card=card, run_id=run_id,
                                mlflow_run_id=mlflow_run_id, store=store)
    except Exception as exc:  # noqa: BLE001
        log(f"[registry] AVISO: no se pudo registrar el modelo ({type(exc).__name__}: {exc}). "
            "El entrenamiento terminó bien; puedes registrarlo a mano con "
            "'python -m fl_edge.registry.models register'.")
        return None
    log(f"[registry] modelo registrado -> {model_name} v{info['version']} ({info['status']}: {info['reason']}) "
        f"s3://…/{info['path_tflite']} sha256={info['sha256'][:12]}…")
    return info


# ------------------------------------------------------------------- life cycle

def _event(cur, id_version: int, from_status: Optional[str], to_status: str,
           reason: Optional[str], actor: str) -> None:
    cur.execute("""INSERT INTO MODEL_VERSION_EVENT (ID_MODEL_VERSION, FROM_STATUS, TO_STATUS, REASON, ACTOR)
                   VALUES (%s, %s, %s, %s, %s)""", (id_version, from_status, to_status, reason, actor))


def set_status(db_url: str, model_name: str, version: int, target: str,
               reason: Optional[str] = None, actor: str = "cli") -> Dict[str, Any]:
    """Move a version along its life cycle (see TRANSITIONS). Publishing one version sends
    the previously published version of the same model back to approved."""
    import psycopg

    if target not in STATUSES:
        raise ValueError(f"estado desconocido {target!r} (válidos: {', '.join(STATUSES)})")
    with psycopg.connect(db_url, connect_timeout=5) as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("""SELECT mv.ID, mv.STATUS, mv.STORAGE, mv.ID_MODEL FROM MODEL_VERSION mv
                       JOIN MODEL m ON m.ID = mv.ID_MODEL
                       WHERE m.NAME = %s AND mv.VERSION = %s FOR UPDATE OF mv""", (model_name, version))
        row = cur.fetchone()
        if row is None:
            raise LookupError(f"no existe {model_name} v{version}")
        id_version, current, storage, id_model = row
        if target not in TRANSITIONS[current]:
            allowed = ", ".join(sorted(TRANSITIONS[current])) or "ninguno"
            raise ValueError(f"{model_name} v{version} está '{current}': no puede pasar a '{target}' "
                             f"(permitidos: {allowed})")
        if target in ("approved", "published") and storage != "s3":
            raise ValueError(f"{model_name} v{version} se registró en disco local (antes de B1) y no está "
                             "en S3: regístrala de nuevo con 'register'")
        demoted = None
        if target == "published":
            cur.execute("""SELECT ID, VERSION FROM MODEL_VERSION WHERE ID_MODEL = %s AND STATUS = 'published'
                           FOR UPDATE""", (id_model,))
            prev = cur.fetchone()
            if prev:
                demoted = prev[1]
                cur.execute("""UPDATE MODEL_VERSION SET STATUS = 'approved', STATUS_REASON = %s,
                                   STATUS_CHANGED_AT_UTC = (NOW() AT TIME ZONE 'UTC') WHERE ID = %s""",
                            (f"reemplazada por v{version}", prev[0]))
                _event(cur, prev[0], "published", "approved", f"reemplazada por v{version}", actor)
        cur.execute("""UPDATE MODEL_VERSION SET STATUS = %s, STATUS_REASON = %s,
                           STATUS_CHANGED_AT_UTC = (NOW() AT TIME ZONE 'UTC') WHERE ID = %s""",
                    (target, reason, id_version))
        _event(cur, id_version, current, target, reason, actor)
    return {"model": model_name, "version": version, "from": current, "to": target,
            "previous_published": demoted}


def list_versions(db_url: str, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
    import psycopg

    with psycopg.connect(db_url, connect_timeout=5) as conn:
        cur = conn.execute(
            """SELECT m.NAME, mv.VERSION, mv.STATUS, (mv.METRICS->>'test_accuracy')::float AS ACC,
                      mv.STORAGE, mv.RUN_ID, mv.SHA256, mv.CREATED_AT_UTC, mv.STATUS_REASON
               FROM MODEL_VERSION mv JOIN MODEL m ON m.ID = mv.ID_MODEL
               WHERE %s::text IS NULL OR m.NAME = %s
               ORDER BY m.NAME, mv.VERSION""", (model_name, model_name))
        cols = [d.name.lower() for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def show_version(db_url: str, model_name: str, version: int) -> Dict[str, Any]:
    import psycopg

    with psycopg.connect(db_url, connect_timeout=5) as conn:
        cur = conn.execute(
            """SELECT m.NAME, mv.* FROM MODEL_VERSION mv JOIN MODEL m ON m.ID = mv.ID_MODEL
               WHERE m.NAME = %s AND mv.VERSION = %s""", (model_name, version))
        row = cur.fetchone()
        if row is None:
            raise LookupError(f"no existe {model_name} v{version}")
        out = dict(zip([d.name.lower() for d in cur.description], row))
        ev = conn.execute("""SELECT FROM_STATUS, TO_STATUS, REASON, ACTOR, AT_UTC FROM MODEL_VERSION_EVENT
                             WHERE ID_MODEL_VERSION = %s ORDER BY AT_UTC, ID""", (out["id"],))
        out["events"] = [dict(zip(["from", "to", "reason", "actor", "at_utc"], r)) for r in ev.fetchall()]
        return out


# ------------------------------------------------------------------------- CLI

def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="fl_edge.registry.models", description="Registro de modelos (B1)")
    ap.add_argument("--db-url", default=None, help="por defecto DATABASE_URL o POSTGRES_*")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="registra una versión nueva (sube a S3)")
    r.add_argument("--model", required=True, help="nombre del modelo (ej. har-mlp)")
    r.add_argument("--tflite", required=True)
    r.add_argument("--keras", help="opcional")
    r.add_argument("--metrics", help="JSON, ej. '{\"test_accuracy\": 0.93}'")
    r.add_argument("--card", help="JSON con datos extra de la ficha (labels, dataset, ...)")
    r.add_argument("--run-id", help="corrida que lo entrenó (RUN_FL.RUN_ID)")
    r.add_argument("--description")
    r.add_argument("--task-type", default="classification")
    ls = sub.add_parser("list", help="versiones registradas")
    ls.add_argument("--model")
    for name in ("show", "approve", "publish", "archive"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--version", required=True, type=int)
        if name != "show":
            p.add_argument("--reason")
    a = ap.parse_args(argv)
    db = a.db_url or db_url_from_env()

    try:
        if a.cmd == "register":
            metrics = json.loads(a.metrics) if a.metrics else None
            card = json.loads(a.card) if a.card else None
            if a.run_id and metrics is None:
                metrics = _run_metrics(db, a.run_id)
            info = register_version(db, a.model, a.tflite, a.keras, metrics=metrics, description=a.description,
                                    task_type=a.task_type, card=card, run_id=a.run_id, actor="cli")
            print(json.dumps(info, indent=2, ensure_ascii=False))
        elif a.cmd == "list":
            rows = list_versions(db, a.model)
            print(f"{'modelo':<20} {'ver':>4} {'estado':<10} {'precisión':>9} {'dónde':<6} corrida")
            for x in rows:
                acc = f"{x['acc']:.4f}" if x["acc"] is not None else "-"
                print(f"{x['name']:<20} {x['version']:>4} {x['status']:<10} {acc:>9} {x['storage'] or '-':<6} "
                      f"{x['run_id'] or '-'}")
        elif a.cmd == "show":
            print(json.dumps(show_version(db, a.model, a.version), indent=2, ensure_ascii=False, default=str))
        else:
            target = {"approve": "approved", "publish": "published", "archive": "archived"}[a.cmd]
            res = set_status(db, a.model, a.version, target, a.reason)
            extra = f" (v{res['previous_published']} vuelve a approved)" if res["previous_published"] else ""
            print(f"{a.model} v{a.version}: {res['from']} -> {res['to']}{extra}")
    except (LookupError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_metrics(db_url: str, run_id: str) -> Optional[Dict[str, Any]]:
    """Central metrics of the last round of a run (for a manual registration)."""
    import psycopg

    with psycopg.connect(db_url, connect_timeout=5) as conn:
        row = conn.execute("""SELECT CENTRAL_ACCURACY, CENTRAL_LOSS, ROUND_NUMBER FROM ROUND_FL
                              WHERE RUN_ID = %s ORDER BY ROUND_NUMBER DESC LIMIT 1""", (run_id,)).fetchone()
    if row is None or row[0] is None:
        return None
    return {"test_accuracy": float(row[0]), "test_loss": float(row[1]) if row[1] is not None else None,
            "round": int(row[2])}


if __name__ == "__main__":
    sys.exit(_main())
