from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd


def _validate_classification(csv_path: Path, sample_path: Path, prefix: str) -> list[str]:
    errors: list[str] = []
    if not csv_path.exists():
        return [f"{prefix}1.csv is missing"]
    pred = pd.read_csv(csv_path)
    sample = pd.read_csv(sample_path)
    if list(pred.columns) != ["test_idx", "label"]:
        errors.append(f"{prefix}1.csv columns must be exactly: test_idx,label")
    if len(pred) != len(sample):
        errors.append(f"{prefix}1.csv row count {len(pred)} != sample row count {len(sample)}")
    if not pred["test_idx"].equals(sample["test_idx"]):
        errors.append(f"{prefix}1.csv test_idx order must match sample_submission.csv")
    if pred["label"].isna().any():
        errors.append(f"{prefix}1.csv contains missing labels")
    if not pd.api.types.is_integer_dtype(pred["label"]):
        errors.append(f"{prefix}1.csv label column must be integer typed")
    return errors


def _validate_recommendation(csv_path: Path, data_dir: Path, prefix: str) -> list[str]:
    errors: list[str] = []
    if not csv_path.exists():
        return [f"{prefix}2.csv is missing"]
    pred = pd.read_csv(csv_path)
    test = pd.read_csv(data_dir / "test.csv")
    item_set = set(pd.read_csv(data_dir / "item.csv")["iid"].astype(str))
    if list(pred.columns) != ["uid", "prediction"]:
        errors.append(f"{prefix}2.csv columns must be exactly: uid,prediction")
    if len(pred) != len(test):
        errors.append(f"{prefix}2.csv row count {len(pred)} != test row count {len(test)}")
    if not pred["uid"].equals(test["uid"]):
        errors.append(f"{prefix}2.csv uid order must match test.csv")
    for idx, value in enumerate(pred["prediction"].astype(str)):
        items = [part.strip() for part in value.split(",") if part.strip()]
        if len(items) != 10:
            errors.append(f"{prefix}2.csv row {idx} prediction length is {len(items)}, expected 10")
            break
        if len(set(items)) != 10:
            errors.append(f"{prefix}2.csv row {idx} contains duplicate item ids")
            break
        invalid = [iid for iid in items if iid not in item_set]
        if invalid:
            errors.append(f"{prefix}2.csv row {idx} contains invalid item id {invalid[0]}")
            break
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AFAC2026 prediction files.")
    parser.add_argument("--submission-dir", default="submission")
    parser.add_argument("--classification-sample", default="data/A分类/sample_submission.csv")
    parser.add_argument("--recommendation-dir", default="data/A推荐")
    parser.add_argument("--prefix", default="A", choices=["A", "B"])
    args = parser.parse_args()

    sub = Path(args.submission_dir)
    cls_name = f"{args.prefix}1.csv"
    rec_name = f"{args.prefix}2.csv"
    errors: list[str] = []
    errors.extend(_validate_classification(sub / cls_name, Path(args.classification_sample), args.prefix))
    errors.extend(_validate_recommendation(sub / rec_name, Path(args.recommendation_dir), args.prefix))

    zip_path = sub / "prediction.zip"
    if not zip_path.exists():
        errors.append("prediction.zip is missing")
    else:
        with zipfile.ZipFile(zip_path) as zf:
            names = sorted(zf.namelist())
        expected = [cls_name, rec_name]
        if names != expected:
            errors.append(f"prediction.zip must contain only {expected}, got {names}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        sys.exit(1)
    print("OK: submission files pass local format validation")


if __name__ == "__main__":
    main()

