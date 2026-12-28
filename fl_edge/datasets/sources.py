"""Where dataset files come from: Kaggle (default) or a local file/folder.

Kaggle is the validation source of the thesis (datasets and, later, pre-trained
models). Downloads use the official `kagglehub` client. Public datasets do not
need an account; if Kaggle asks for one, set KAGGLE_API_TOKEN (or KAGGLE_USERNAME
and KAGGLE_KEY) only for that command (docker compose exec -e KAGGLE_API_TOKEN=... ),
never in .env. Only the server downloads (IT side): devices
never reach the internet.

A local path (zip, folder or file) can replace the download, for servers without
internet. In both cases the sha256 of every file used is kept as provenance.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from typing import Dict, Optional, Tuple

from fl_edge.storage import cache_dir


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_nested(folder: str) -> None:
    """Extract every zip inside folder (some datasets ship a zip inside a zip)."""
    changed = True
    while changed:
        changed = False
        for root, _, files in os.walk(folder):
            for name in files:
                if name.lower().endswith(".zip"):
                    path = os.path.join(root, name)
                    target = os.path.join(root, name[:-4] + "_unzipped")
                    if not os.path.isdir(target):
                        with zipfile.ZipFile(path) as z:
                            z.extractall(target)
                        changed = True


def fetch(kaggle_handle: str, local: Optional[str] = None) -> Tuple[str, Dict]:
    """Folder with the dataset files and its provenance."""
    if local:
        if not os.path.exists(local):
            raise FileNotFoundError(f"no existe {local}")
        if os.path.isdir(local):
            folder = local
        else:
            folder = os.path.join(cache_dir("sources"), os.path.basename(local) + "_unzipped")
            if local.lower().endswith(".zip"):
                if not os.path.isdir(folder):
                    with zipfile.ZipFile(local) as z:
                        z.extractall(folder)
            else:
                os.makedirs(folder, exist_ok=True)
                import shutil

                shutil.copy(local, folder)
        # A local copy of the same Kaggle dataset (server without internet)
        source = {"type": "local", "path": os.path.abspath(local), "handle": kaggle_handle,
                  "url": f"https://www.kaggle.com/datasets/{kaggle_handle}"}
    else:
        os.environ.setdefault("KAGGLEHUB_CACHE", cache_dir("kaggle"))
        import kagglehub

        try:
            folder = kagglehub.dataset_download(kaggle_handle)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"no se pudo descargar '{kaggle_handle}' de Kaggle ({exc}). Si pide autenticación, "
                "pásalo solo en el comando: docker compose exec -e KAGGLE_API_TOKEN=... "
                "(kaggle.com > Settings > API), "
                "o pasa un archivo local con --source.") from exc
        source = {"type": "kaggle", "handle": kaggle_handle,
                  "url": f"https://www.kaggle.com/datasets/{kaggle_handle}",
                  "version_path": folder}
    _extract_nested(folder)
    files = {}
    for root, _, names in os.walk(folder):
        for name in sorted(names):
            if not name.lower().endswith(".zip"):
                p = os.path.join(root, name)
                files[os.path.relpath(p, folder)] = _sha256_file(p)
    source["files_sha256"] = files
    return folder, source
