"""A2 v23 empty-history segmented calibration.

Validation-only by default:
- builds the same cold sources used by the v20 family,
- segments empty-history users by high-support user-profile groups,
- learns a conservative top-10 reorder/fusion policy on a tune half,
- reports empty-bucket lift on a held-out eval half across multiple seeds.

The script never modifies A1 files.  Full-data submission generation is exposed
as a separate mode and only changes empty-history rows in a supplied A2 base CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _add_uid_features,
    _build_feature_bridge_index,
    _build_item_feature_bridge,
    _build_models,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _fit_cold_start_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
    _split_seq,
)
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder  # noqa: E402
import xgboost as xgb  # noqa: E402


BASE_WEIGHTS = {
    "cold": {
        "last": 0.0,
        "seq": 0.0,
        "count": 0.0,
        "seen_self": 0.0,
        "user": 0.05,
        "user_pair": 0.2,
        "user_group": 5.0,
        "item_feature": 0.0,
        "pop": 0.4,
        "signature": 0.0,
        "diffusion": 0.0,
        "novelty": 0.0,
        "group_pop": 1.0,
        "user_feature_bridge": 0.0,
        "icat0_penalty": 0.0,
        "profile_pop": 0.0,
        "seq_embed": 0.0,
        "emb_sim": 0.0,
        "profile_embed": 0.0,
        "pred_embed": 0.0,
    },
    "history": {
        "last": 3.0,
        "seq": 1.2,
        "count": 0.7,
        "seen_self": 12.0,
        "user": 0.25,
        "user_pair": 0.1,
        "user_group": 0.15,
        "item_feature": 0.02,
        "pop": 0.4,
        "signature": 5.5,
        "diffusion": 0.0,
        "novelty": 0.0,
        "user_feature_bridge": 0.0,
        "icat0_penalty": 0.0,
        "profile_pop": 0.0,
        "seq_embed": 0.0,
        "emb_sim": 0.0,
        "profile_embed": 0.0,
        "pred_embed": 0.0,
    },
}


PROFILE_GROUPS: list[tuple[str, ...]] = [
    ("u_cat_01", "u_cat_02", "u_cat_04", "u_cat_08"),
    ("u_cat_01", "u_cat_05", "u_cat_08"),
    ("u_cat_01", "u_cat_06", "u_cat_07", "u_cat_08"),
    ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
    ("u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_01", "u_cat_04"),
    ("u_cat_01", "u_cat_07"),
    ("u_cat_06", "u_cat_07"),
    ("u_cat_01",),
]


@dataclass(frozen=True)
class Config:
    name: str
    lock_top: int
    weights: tuple[tuple[str, float], ...]


def data_dir() -> Path:
    for path in [ROOT / "data" / "rec_data", ROOT / "data" / "A推荐"]:
        if (path / "train.csv").exists() and (path / "test.csv").exists():
            return path
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def split_pred(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def is_empty_history(value: object) -> bool:
    return len(_split_seq(value)) == 0


def ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred[:10].index(str(target)) + 2)
    except ValueError:
        return 0.0


def group_key(row, group: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(getattr(row, col)) for col in group)


def group_name(group: tuple[str, ...]) -> str:
    return "+".join(group)


def support_tier(support: int) -> str:
    if support >= 300:
        return "support_ge300"
    if support >= 120:
        return "support_120_299"
    if support >= 40:
        return "support_40_119"
    return "support_lt40"


def build_group_tables(train: pd.DataFrame, user: pd.DataFrame) -> tuple[dict, dict]:
    joined = train.merge(user, on="uid", how="left")
    counters: dict[tuple[str, ...], dict[tuple[str, ...], Counter[str]]] = {
        group: defaultdict(Counter) for group in PROFILE_GROUPS if all(c in joined.columns for c in group)
    }
    for row in joined.itertuples(index=False):
        target = str(row.target_iid)
        for group in counters:
            counters[group][group_key(row, group)][target] += 1
    ranked = {
        group: {key: [iid for iid, _ in counter.most_common(100)] for key, counter in values.items()}
        for group, values in counters.items()
    }
    support = {
        group: {key: int(sum(counter.values())) for key, counter in values.items()}
        for group, values in counters.items()
    }
    return ranked, support


def fit_cold_start_xgb_cpu(train: pd.DataFrame, user: pd.DataFrame) -> dict:
    train_user = _add_uid_features(train.merge(user, on="uid", how="left"))
    feature_cols = [
        col
        for col in train_user.columns
        if col.startswith("u_cat_") or col.startswith("uid_mod_") or col.startswith("uid_bin_")
    ]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(train_user[feature_cols].astype(str))
    x_uid = train_user[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x_train = np.hstack([x_uid, x_cat]).astype(np.float32)
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=650,
        max_depth=5,
        learning_rate=0.035,
        subsample=0.92,
        colsample_bytree=0.92,
        min_child_weight=1.5,
        reg_lambda=3.0,
        reg_alpha=0.05,
        tree_method="hist",
        device="cpu",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train, verbose=False)
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder, "feature_cols": feature_cols}


def choose_segment(row, support: dict, min_support: int) -> tuple[str, tuple[str, ...] | None, int]:
    best_group = None
    best_support = 0
    best_score = -1.0
    for group in PROFILE_GROUPS:
        if group not in support or not all(hasattr(row, col) for col in group):
            continue
        s = support[group].get(group_key(row, group), 0)
        if s < min_support:
            continue
        score = len(group) * 1000.0 + math.log1p(s)
        if score > best_score:
            best_group = group
            best_support = s
            best_score = score
    if best_group is None:
        return "fallback", None, 0
    return f"{group_name(best_group)}|{support_tier(best_support)}", best_group, best_support


def group_rank(row, ranked: dict, support: dict, popularity: list[str], min_support: int) -> tuple[list[str], str, int]:
    segment, group, sup = choose_segment(row, support, min_support)
    if group is None:
        return popularity[:100], segment, sup
    key = group_key(row, group)
    items = ranked[group].get(key, [])
    out = list(items)
    seen = set(out)
    out.extend([iid for iid in popularity if iid not in seen][: max(0, 100 - len(out))])
    return out[:100], segment, sup


def make_configs(include_student: bool) -> list[Config]:
    configs: list[Config] = [Config("base", 0, (("base", 1.0),))]
    sources = ["rule", "lr", "xgb", "group", "pop"]
    if include_student:
        sources.append("student")
    for src in sources:
        configs.append(Config(f"{src}_only", 0, ((src, 1.0),)))
    for lock in [0, 1, 2, 3]:
        for src in sources:
            for weight in [0.25, 0.5, 1.0, 2.0, 4.0]:
                configs.append(Config(f"lock{lock}_base_{src}_{weight:g}", lock, (("base", 1.0), (src, weight))))
        for gw in [0.5, 1.0, 2.0]:
            for xw in [0.5, 1.0, 2.0]:
                configs.append(Config(f"lock{lock}_base_group_{gw:g}_xgb_{xw:g}", lock, (("base", 1.0), ("group", gw), ("xgb", xw))))
        for gw in [0.5, 1.0, 2.0]:
            configs.append(Config(f"lock{lock}_base_group_{gw:g}_pop_0.25", lock, (("base", 1.0), ("group", gw), ("pop", 0.25))))
        if include_student:
            for sw in [1.0, 2.0, 4.0]:
                configs.append(Config(f"lock{lock}_base_student_{sw:g}_group_1", lock, (("base", 1.0), ("student", sw), ("group", 1.0))))
    unique = {}
    for cfg in configs:
        unique[(cfg.lock_top, cfg.weights)] = cfg
    return list(unique.values())


def apply_config(sources: dict[str, list[str]], cfg: Config, top_k: int = 10) -> list[str]:
    base = sources["base"]
    locked = [iid for iid in base[: cfg.lock_top]]
    if cfg.name == "base":
        return base[:top_k]
    weighted = []
    for name, weight in cfg.weights:
        items = sources.get(name, [])
        if not items or weight <= 0:
            continue
        if locked:
            items = [iid for iid in items if iid not in locked]
        weighted.append((items, weight))
    tail = _fuse_ranked_lists(weighted, 100) if weighted else []
    out = list(locked)
    for iid in tail + base:
        if iid not in out:
            out.append(iid)
        if len(out) >= top_k:
            break
    return out[:top_k]


def mean_score(indices: Iterable[int], preds_by_cfg: dict[str, list[list[str]]], cfg_name: str, targets: list[str]) -> float:
    vals = [ndcg(preds_by_cfg[cfg_name][i], targets[i]) for i in indices]
    return float(np.mean(vals)) if vals else 0.0


def load_student_predictions(users: pd.DataFrame, train: pd.DataFrame, user: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    model_path = ROOT / "models" / "cold_student.pt"
    if not model_path.exists():
        return {}
    try:
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import OneHotEncoder
    except Exception:
        return {}

    user_cols = [c for c in user.columns if c != "uid"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    encoder.fit(user[user_cols])
    input_dim = encoder.transform(user.iloc[[0]][user_cols]).shape[1]
    target_ids = sorted(train["target_iid"].astype(str).unique().tolist())

    class StudentNet(nn.Module):
        def __init__(self, inp_dim: int, num_targs: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(inp_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_targs),
            )

        def forward(self, x):
            return self.net(x)

    try:
        student = StudentNet(input_dim, len(target_ids))
        state = torch.load(str(model_path), map_location="cpu", weights_only=True)
        student.load_state_dict(state)
        student.eval()
        x_user = encoder.transform(users[user_cols])
        with torch.no_grad():
            scores = student(torch.from_numpy(x_user).float()).numpy()
    except Exception:
        return {}

    out = {}
    for idx, row in enumerate(users.itertuples(index=False)):
        k = min(top_k, scores.shape[1])
        top = np.argpartition(scores[idx], -k)[-k:]
        top = top[np.argsort(scores[idx, top])[::-1]]
        out[str(row.uid)] = [target_ids[j] for j in top]
    return out


def build_sources(
    rows: pd.DataFrame,
    train: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    min_support: int,
    include_student: bool,
) -> tuple[list[dict], dict]:
    models = _build_models(train, user, item)
    bridge = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    item_index = _item_feature_index(item)
    popularity = [str(iid) for iid, _ in models["popularity"].most_common()]
    seen = set(popularity)
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in seen])

    empty = rows[rows["item_seq_raw"].map(is_empty_history)].copy()
    cold_model = _fit_cold_start_classifier(train, user, item["iid"].astype(str).tolist())
    cold_xgb_model = fit_cold_start_xgb_cpu(train, user)
    lr_preds = _cold_start_predictions(cold_model, empty, 100) if not empty.empty else {}
    xgb_preds = _cold_start_xgb_predictions(cold_xgb_model, empty, 100) if not empty.empty else {}
    student_preds = load_student_predictions(empty, train, user, 100) if include_student and not empty.empty else {}
    group_ranked, group_support = build_group_tables(train, user)

    source_rows = []
    support_values = []
    for row in rows.itertuples(index=False):
        rule = _score_user(row, models, item, item_index, popularity, 100, BASE_WEIGHTS)
        group_items, segment, support = group_rank(row, group_ranked, group_support, popularity, min_support)
        uid = str(row.uid)
        base_parts = [(lr_preds.get(uid, []), 1.5), (rule, 1.0)]
        if uid in xgb_preds:
            base_parts.append((xgb_preds[uid], 1.2))
        base = _fuse_ranked_lists([(items, w) for items, w in base_parts if items], 100)
        sources = {
            "base": base,
            "rule": rule,
            "lr": lr_preds.get(uid, popularity[:100]),
            "xgb": xgb_preds.get(uid, popularity[:100]),
            "group": group_items,
            "pop": popularity[:100],
        }
        if include_student and uid in student_preds:
            sources["student"] = student_preds[uid]
        source_rows.append({"uid": uid, "sources": sources, "segment": segment, "support": support})
        support_values.append(support)
    meta = {
        "student_available": bool(student_preds),
        "support_summary": {
            "mean": float(np.mean(support_values)) if support_values else 0.0,
            "median": float(np.median(support_values)) if support_values else 0.0,
            "min": int(min(support_values)) if support_values else 0,
            "max": int(max(support_values)) if support_values else 0,
        },
    }
    return source_rows, meta


def run_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    seed: int,
    configs: list[Config],
    min_support: int,
    min_tune_n: int,
    min_eval_n: int,
    include_student: bool,
) -> dict:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(1200, int(len(train) * 0.04))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    empty = sparse_valid[sparse_valid["item_seq_raw"].map(is_empty_history)].reset_index(drop=True)
    source_rows, meta = build_sources(empty, inner, user, item, min_support, include_student)
    targets = empty["target_iid"].astype(str).tolist()
    segments = [row["segment"] for row in source_rows]

    preds_by_cfg: dict[str, list[list[str]]] = {}
    for cfg in configs:
        preds_by_cfg[cfg.name] = [apply_config(row["sources"], cfg, 10) for row in source_rows]

    n = len(empty)
    tune_mask = rng.random(n) < 0.5
    tune_idx = [i for i in range(n) if tune_mask[i]]
    eval_idx = [i for i in range(n) if not tune_mask[i]]
    base_tune = mean_score(tune_idx, preds_by_cfg, "base", targets)
    base_eval = mean_score(eval_idx, preds_by_cfg, "base", targets)

    global_scores = [(cfg.name, mean_score(tune_idx, preds_by_cfg, cfg.name, targets)) for cfg in configs]
    global_scores.sort(key=lambda x: x[1], reverse=True)
    global_cfg = global_scores[0][0] if global_scores and global_scores[0][1] > base_tune else "base"

    policy = {}
    segment_counts = Counter(segments)
    for seg in sorted(segment_counts):
        seg_tune = [i for i in tune_idx if segments[i] == seg]
        seg_eval = [i for i in eval_idx if segments[i] == seg]
        if len(seg_tune) < min_tune_n or len(seg_eval) < min_eval_n:
            policy[seg] = {"config": global_cfg, "reason": "fallback_global", "tune_n": len(seg_tune), "eval_n": len(seg_eval)}
            continue
        seg_base = mean_score(seg_tune, preds_by_cfg, "base", targets)
        scores = [(cfg.name, mean_score(seg_tune, preds_by_cfg, cfg.name, targets)) for cfg in configs]
        scores.sort(key=lambda x: x[1], reverse=True)
        best_name, best_score = scores[0]
        if best_score > seg_base:
            policy[seg] = {
                "config": best_name,
                "reason": "segment_best",
                "tune_n": len(seg_tune),
                "eval_n": len(seg_eval),
                "tune_delta": best_score - seg_base,
            }
        else:
            policy[seg] = {
                "config": "base",
                "reason": "segment_no_lift",
                "tune_n": len(seg_tune),
                "eval_n": len(seg_eval),
                "tune_delta": best_score - seg_base,
            }

    eval_preds = []
    eval_base_preds = []
    changed = 0
    for i in eval_idx:
        cfg_name = policy.get(segments[i], {"config": global_cfg})["config"]
        pred = preds_by_cfg[cfg_name][i]
        base = preds_by_cfg["base"][i]
        eval_preds.append(pred)
        eval_base_preds.append(base)
        changed += int(pred != base)

    eval_scores = [ndcg(p, targets[i]) for p, i in zip(eval_preds, eval_idx)]
    eval_base_scores = [ndcg(p, targets[i]) for p, i in zip(eval_base_preds, eval_idx)]
    tune_policy_scores = []
    tune_base_scores = []
    for i in tune_idx:
        cfg_name = policy.get(segments[i], {"config": global_cfg})["config"]
        tune_policy_scores.append(ndcg(preds_by_cfg[cfg_name][i], targets[i]))
        tune_base_scores.append(ndcg(preds_by_cfg["base"][i], targets[i]))

    return {
        "seed": seed,
        "n_valid": int(len(sparse_valid)),
        "empty_n": int(n),
        "empty_tune_n": len(tune_idx),
        "empty_eval_n": len(eval_idx),
        "base_tune": base_tune,
        "base_eval": base_eval,
        "global_tune_best": {"config": global_cfg, "score": global_scores[0][1], "delta_vs_base": global_scores[0][1] - base_tune},
        "policy_tune": {
            "score": float(np.mean(tune_policy_scores)) if tune_policy_scores else 0.0,
            "base": float(np.mean(tune_base_scores)) if tune_base_scores else 0.0,
            "delta": float(np.mean(tune_policy_scores) - np.mean(tune_base_scores)) if tune_policy_scores else 0.0,
        },
        "policy_eval": {
            "score": float(np.mean(eval_scores)) if eval_scores else 0.0,
            "base": float(np.mean(eval_base_scores)) if eval_base_scores else 0.0,
            "delta": float(np.mean(eval_scores) - np.mean(eval_base_scores)) if eval_scores else 0.0,
            "changed": changed,
            "changed_rate": changed / len(eval_idx) if eval_idx else 0.0,
        },
        "segments": dict(segment_counts),
        "policy": policy,
        "meta": meta,
    }


def validate(args) -> dict:
    started = time.time()
    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    include_student = args.student_mode != "none"
    configs = make_configs(include_student)
    results = []
    for seed in seeds:
        print(f"seed={seed} stage=run", flush=True)
        result = run_seed(
            train,
            test,
            user,
            item,
            seed,
            configs,
            args.min_support,
            args.min_tune_n,
            args.min_eval_n,
            include_student,
        )
        print(json.dumps({"seed": seed, "policy_eval": result["policy_eval"], "global": result["global_tune_best"]}, ensure_ascii=False), flush=True)
        results.append(result)

    deltas = [r["policy_eval"]["delta"] for r in results]
    summary = {
        "mode": "validate",
        "data_dir": str(dd),
        "seeds": seeds,
        "student_mode": args.student_mode,
        "student_available_any": any(r["meta"]["student_available"] for r in results),
        "min_support": args.min_support,
        "mean_empty_base_eval": float(np.mean([r["policy_eval"]["base"] for r in results])) if results else 0.0,
        "mean_empty_policy_eval": float(np.mean([r["policy_eval"]["score"] for r in results])) if results else 0.0,
        "mean_empty_delta": float(np.mean(deltas)) if deltas else 0.0,
        "std_empty_delta": float(np.std(deltas)) if deltas else 0.0,
        "wins": int(sum(d > 0 for d in deltas)),
        "mean_changed_rate": float(np.mean([r["policy_eval"]["changed_rate"] for r in results])) if results else 0.0,
        "mean_empty_eval_n": float(np.mean([r["empty_eval_n"] for r in results])) if results else 0.0,
        "runtime_seconds": round(time.time() - started, 3),
    }
    out = {"summary": summary, "results": results}
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)
    return out


def submit(args) -> dict:
    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    base_path = ROOT / args.base_csv
    base = pd.read_csv(base_path)
    test_user = test.merge(user, on="uid", how="left")
    empty = test_user[test_user["item_seq_raw"].map(is_empty_history)].reset_index(drop=True)
    include_student = args.student_mode != "none"
    configs = {cfg.name: cfg for cfg in make_configs(include_student)}
    cfg = configs[args.submit_config]
    source_rows, meta = build_sources(empty, train, user, item, args.min_support, include_student)
    replacement = {row["uid"]: apply_config(row["sources"], cfg, 10) for row in source_rows}

    changed = 0
    out_rows = []
    empty_uids = set(replacement)
    for row in base.itertuples(index=False):
        uid = str(row.uid)
        pred = split_pred(row.prediction)[:10]
        if uid in empty_uids:
            new_pred = replacement[uid]
            changed += int(new_pred != pred)
            pred = new_pred
        out_rows.append((row.uid, pred))

    out_path = ROOT / args.submit_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for uid, pred in out_rows:
            writer.writerow([uid, ",".join(pred)])

    log = {
        "mode": "submit",
        "base_csv": str(base_path),
        "output": str(out_path),
        "submit_config": args.submit_config,
        "empty_rows": len(empty_uids),
        "changed_empty_rows": changed,
        "changed_empty_rate": changed / len(empty_uids) if empty_uids else 0.0,
        "meta": meta,
    }
    log_path = ROOT / args.submit_log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)
    return log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validate", "submit"], default="validate")
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--student-mode", choices=["none", "frozen"], default="frozen")
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--min-tune-n", type=int, default=20)
    parser.add_argument("--min-eval-n", type=int, default=20)
    parser.add_argument("--out", default="logs/a2_parallel/a2_empty_segment_calibration_20260630.json")
    parser.add_argument("--base-csv", default="submission/A2_v22_covis_short_w010_top3.csv")
    parser.add_argument("--submit-config", default="base")
    parser.add_argument("--submit-out", default="submission/A2_v23_empty_segment.csv")
    parser.add_argument("--submit-log", default="logs/a2_parallel/submit_v23_empty_segment_20260630.json")
    args = parser.parse_args()

    if args.mode == "validate":
        validate(args)
    else:
        submit(args)


if __name__ == "__main__":
    main()
