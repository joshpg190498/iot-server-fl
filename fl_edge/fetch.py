"""fl_edge.fetch — device side: download a file from the server artifact gateway.

Runs on the SBC (OT zone). The only file conduit is the gateway (HTTPS, port 8443)
with the device's own certificate; the device never reaches S3 or the internet.
Settings come from /opt/fedsbc/etc/fedsbc.env (the SuperNode exports them):
    SERVER_HTTP_BASE  gateway URL, e.g. https://192.168.1.41:8443
    CERTS_DIR         ca-crt.pem, client-crt.pem, client-key.pem
Files are cached by sha256, so the same partition is downloaded once.
Standard library only (nothing to install on the device).
"""

from __future__ import annotations

import hashlib
import os
import ssl
import tempfile
import urllib.request
from urllib.parse import quote


def _cache_dir() -> str:
    for path in (os.getenv("FEDSBC_DATA_CACHE", ""), "/opt/fedsbc/var/datasets",
                 os.path.join(tempfile.gettempdir(), "fedsbc-datasets")):
        if not path:
            continue
        try:
            os.makedirs(path, exist_ok=True)
            if os.access(path, os.W_OK):
                return path
        except OSError:
            continue
    raise OSError("no hay carpeta de caché escribible para los datos")


def _ssl_context(certs_dir: str) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=os.path.join(certs_dir, "ca-crt.pem"))
    # Python >= 3.13 adds VERIFY_X509_STRICT by default, which also demands optional
    # fields (Authority Key Identifier) that the platform certificates do not carry.
    # The chain, the expiry and the server IP/name are still fully checked.
    ctx.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)
    ctx.load_cert_chain(os.path.join(certs_dir, "client-crt.pem"),
                        os.path.join(certs_dir, "client-key.pem"))
    return ctx


def fetch_dataset(key: str, sha256: str, timeout: float = 300.0) -> str:
    """Local path of datasets/<key>, verified against sha256."""
    path = os.path.join(_cache_dir(), f"{sha256}.npz")
    if os.path.exists(path) and _sha256_file(path) == sha256:
        return path
    base = os.getenv("SERVER_HTTP_BASE", "").rstrip("/")
    certs = os.getenv("CERTS_DIR", "/opt/fedsbc/certs")
    if not base.startswith("https://"):
        raise RuntimeError("SERVER_HTTP_BASE debe ser la pasarela https (ver /opt/fedsbc/etc/fedsbc.env)")
    url = f"{base}/datasets/{quote(key)}"
    h = hashlib.sha256()
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=timeout, context=_ssl_context(certs)) as resp, \
            open(tmp, "wb") as out:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != sha256:
        os.remove(tmp)
        raise ValueError(f"{key}: sha256 no coincide (descarga corrupta o cambiada)")
    os.replace(tmp, path)
    return path


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
