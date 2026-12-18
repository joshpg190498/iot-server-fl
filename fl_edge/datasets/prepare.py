"""Prepare a dataset on the server (download, split, upload to S3). Run once.

    uv run python -m fl_edge.datasets.prepare har
    uv run python -m fl_edge.datasets.prepare har --source /app/data/har.zip   (no internet)
    uv run python -m fl_edge.datasets.prepare har --no-upload                  (local test)
"""

from __future__ import annotations

import argparse
import json
import sys

from fl_edge.datasets.registry import SPECS, prepare


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Prepara un dataset para los experimentos")
    p.add_argument("name", choices=sorted(SPECS))
    p.add_argument("--source", help="zip, carpeta o archivo local en lugar de descargar de Kaggle")
    p.add_argument("--no-upload", action="store_true", help="no subir a S3 (solo caché local)")
    args = p.parse_args(argv)

    spec = SPECS[args.name]
    print(f"[dataset] {spec.name} {spec.version} <- "
          f"{args.source or 'kaggle.com/datasets/' + spec.kaggle}")
    b = prepare(args.name, local=args.source, upload=not args.no_upload)
    split = b.meta["split"]
    for part in ("train", "val", "test"):
        s = split[part]
        print(f"[dataset]   {part:<5} {s['samples']:>6} muestras, {s['groups']:>2} personas, "
              f"clases {s['class_counts']}")
    print(f"[dataset]   personas de validación: {split['val_groups']}")
    print("[dataset]   sha256: " + json.dumps(b.meta["sha256"]))
    print(f"[dataset] listo{'' if args.no_upload else ' (subido a S3: ' + spec.name + '/' + spec.version + '/)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
