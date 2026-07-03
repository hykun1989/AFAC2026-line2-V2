from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from .classification import run_classification
from .recommendation import run_recommendation


def _next_version(versions_dir: Path) -> str:
    versions_dir.mkdir(parents=True, exist_ok=True)
    existing = [d.name for d in versions_dir.iterdir() if d.is_dir()]
    nums = []
    for d in existing:
        if d.startswith("v"):
            try:
                nums.append(int(d[1:]))
            except ValueError:
                pass
    return f"v{max(nums) + 1 if nums else 1}"


def _save_version(
    version: str,
    cls_csv: Path,
    rec_csv: Path,
    zip_path: Path,
    cls_log: Path,
    rec_log: Path,
    manifest: dict,
    versions_dir: Path,
) -> Path:
    vdir = versions_dir / version
    vdir.mkdir(parents=True, exist_ok=True)
    # Copy outputs
    if cls_csv.exists():
        (vdir / cls_csv.name).write_bytes(cls_csv.read_bytes())
    if rec_csv.exists():
        (vdir / rec_csv.name).write_bytes(rec_csv.read_bytes())
    if cls_log.exists():
        (vdir / cls_log.name).write_bytes(cls_log.read_bytes())
    if rec_log.exists():
        (vdir / rec_log.name).write_bytes(rec_log.read_bytes())
    (vdir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    # Copy zip
    vzip = vdir / "prediction.zip"
    if zip_path.exists():
        vzip.write_bytes(zip_path.read_bytes())
    return vzip


def run_all(
    classification_npz: str | Path,
    classification_sample: str | Path,
    recommendation_dir: str | Path,
    output_dir: str | Path = "submission",
    log_dir: str | Path = "logs",
    seed: int = 2026,
    prefix: str = "A",
) -> dict:
    started = time.time()
    output_dir = Path(output_dir)
    log_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    cls_csv = output_dir / f"{prefix}1.csv"
    rec_csv = output_dir / f"{prefix}2.csv"
    cls_log = log_dir / f"trajectory_{prefix}1.json"
    rec_log = log_dir / f"trajectory_{prefix}2.json"

    cls_result = None
    if classification_npz:
        cls_result = run_classification(
            classification_npz,
            classification_sample,
            cls_csv,
            cls_log,
            seed=seed,
        )
    rec_result = run_recommendation(
        recommendation_dir,
        rec_csv,
        rec_log,
        seed=seed,
    )

    zip_path = output_dir / "prediction.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if cls_csv.exists():
            zf.write(cls_csv, arcname=cls_csv.name)
        zf.write(rec_csv, arcname=rec_csv.name)

    manifest = {
        "created_at_unix": int(time.time()),
        "prefix": prefix,
        "prediction_zip": str(zip_path),
        "recommendation": rec_result,
        "runtime_seconds": round(time.time() - started, 3),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save snapshot to versions/
    versions_dir = Path(__file__).resolve().parents[2] / "versions"
    version = _next_version(versions_dir)
    vzip = _save_version(version, cls_csv, rec_csv, zip_path, cls_log, rec_log, manifest, versions_dir)
    manifest["version"] = version
    manifest["version_zip"] = str(vzip)

    return manifest

