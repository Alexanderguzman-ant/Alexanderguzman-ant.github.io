#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_pipeline.py — Orquestador reproducible del proyecto People Analytics
========================================================================
Ejecuta las 4 etapas en orden determinista y genera `data/audit_manifest.json`
con hashes SHA-256 de todas las tablas de entrada y salida, semillas y versiones.

USO:
    python run_pipeline.py
"""
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"

STEPS = [
    ("1_simulacion_base", [sys.executable, "simulate.py", "--seed", "42"]),
    ("2_causal_y_roi", [sys.executable, "analisis_causal_roi.py"]),
    ("3_modelo_predictivo", [sys.executable, "modelo_predictivo.py"]),
    ("4_calidad_y_metadatos", [sys.executable, "generar_calidad_metadatos.py"]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_pkg_versions() -> dict:
    pkgs = ["numpy", "pandas", "scipy", "sklearn", "statsmodels"]
    out = {}
    for p in pkgs:
        try:
            mod = __import__(p)
            out[p] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[p] = "not_installed"
    return out


def write_manifest(durations: dict) -> Path:
    files = {}
    for sub in ["Tablas_people_analytics", "Tablas_modelos"]:
        folder = DATA_DIR / sub
        if folder.exists():
            for csv_path in sorted(folder.glob("*.csv")):
                rel = str(csv_path.relative_to(BASE)).replace("\\", "/")
                files[rel] = {
                    "bytes": csv_path.stat().st_size,
                    "sha256": sha256_file(csv_path),
                }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": get_pkg_versions(),
        "seeds": {
            "simulate.py": 42,
            "analisis_causal_roi.py": 1,
            "modelo_predictivo.py": 1,
        },
        "step_durations_sec": durations,
        "artifacts": files,
    }
    out_path = DATA_DIR / "audit_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main():
    durations = {}
    for label, cmd in STEPS:
        print(f"\n{'=' * 72}\nEJECUTANDO {label}: {' '.join(cmd)}\n{'=' * 72}", flush=True)
        t0 = datetime.now(timezone.utc)
        res = subprocess.run(cmd, cwd=BASE)
        if res.returncode != 0:
            raise SystemExit(f"Error en paso {label} (exit code {res.returncode}).")
        durations[label] = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)

    mpath = write_manifest(durations)
    print(f"\nPipeline completo OK. Manifiesto de auditoría guardado en: {mpath}")


if __name__ == "__main__":
    main()
