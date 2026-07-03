"""Train learned A2 candidate rankers.

Modes:
- lgbm_cls: LightGBM binary classifier
- xgb_cls: XGBoost binary classifier
- cat_cls: CatBoost binary classifier
- torch_mlp: small GPU-capable MLP classifier

The script builds supervised candidate-level samples from train.csv, scores
test candidate pools, blends with the v20 anchor, and writes an A2 csv plus an
anchor-aware summary.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def first_existing(paths: list[str]) -> Path:
    for rel in paths:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError(paths)


def parse_items(s) -> list[str]:
    return [] if not isinstance(s, str) or not s else [x for x in s.split(",") if x]


def hist_bucket(n: int) -> str:
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def unique_top(items, k=10):
    out = []
    for x in items:
        if x not in out:
            out.append(x)
        if len(out) >= k:
            break
    return out


def load_data():
    train = pd.read_csv(first_existing(["data/rec_data/train.csv", "data/A推荐/train.csv"]))
    test = pd.read_csv(first_existing(["data/rec_data/test.csv", "data/A推荐/test.csv"]))
    item = pd.read_csv(first_existing(["data/rec_data/item.csv", "data/A推荐/item.csv"]))
    base = pd.read_csv(first_existing(["submission/A2_v20_fusion.csv"])).sort_values("uid")
    base["anchor_items"] = base["prediction"].apply(parse_items)
    for df in [train, test]:
        df["hist_items"] = df["item_seq_dedup"].apply(parse_items)
        df["hist_len"] = df["hist_items"].apply(len)
        df["bucket"] = df["hist_len"].apply(hist_bucket)
    test_df = test[["uid", "hist_items", "bucket"]].merge(base[["uid", "anchor_items"]], on="uid", how="left")
    return train, test_df, item


def load_existing_preds():
    paths = {
        "v15": "submission/A2_v15.csv",
        "v20": "submission/A2_v20_fusion.csv",
        "v21": "submission/A2_v21_bucket_fusion.csv",
        "v25": "submission/A2_v25_lowchurn_len23_k8_tail3_w008_cap005.csv",
        "v26": "submission/A2_v26_v1_conservative_len1_len23_k7_tail3_w008_cap003.csv",
        "v27": "submission/A2_v27_v2_covis_k5_l1_005_l23_012.csv",
    }
    preds = {}
    for name, rel in paths.items():
        p = ROOT / rel
        if p.exists():
            tmp = pd.read_csv(p)
            preds[name] = dict(zip(tmp["uid"], tmp["prediction"].apply(parse_items)))
    return preds


def build_sources(train, item):
    pop = Counter(train["target_iid"].astype(str))
    transition = defaultdict(Counter)
    covis = defaultdict(Counter)
    for _, r in train.iterrows():
        hist = r["hist_items"]
        target = str(r["target_iid"])
        if hist:
            transition[hist[-1]][target] += 5
            for h in hist[-5:]:
                covis[h][target] += 1
        for a, b in zip(hist[-8:], hist[-7:]):
            transition[a][b] += 1
            covis[a][b] += 1
            covis[b][a] += 1
        for h in hist:
            pop[h] += 1
    meta = item.set_index("iid").to_dict("index")
    cat_items = defaultdict(list)
    for iid, row in meta.items():
        key = (row.get("i_cat_01"), row.get("i_cat_02"), row.get("i_cat_03"))
        cat_items[key].append(iid)
    for arr in cat_items.values():
        arr.sort(key=lambda x: pop.get(x, 0), reverse=True)
    sim = {}
    sim_path = ROOT / "data" / "rec_data" / "item_embedding_sim.pkl"
    if sim_path.exists():
        try:
            obj = pickle.loads(sim_path.read_bytes())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sim[str(k)] = [str(x) for x, _ in sorted(v.items(), key=lambda kv: kv[1], reverse=True)[:80]]
                    elif isinstance(v, (list, tuple)):
                        sim[str(k)] = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in v[:80]]
        except Exception:
            sim = {}
    return pop, transition, covis, sim, meta, cat_items


def candidate_pool(uid, hist, anchor=None, target=None, max_items=120):
    cand = []
    if anchor:
        cand += anchor[:30]
    if target:
        cand.append(str(target))
    if hist:
        last = hist[-1]
        cand += [x for x, _ in TRANS[last].most_common(80)]
        for h in hist[-4:]:
            cand += [x for x, _ in COVIS[h].most_common(60)]
        for h in hist[-3:]:
            cand += SIM.get(h, [])[:50]
            row = META.get(h)
            if row:
                key = (row.get("i_cat_01"), row.get("i_cat_02"), row.get("i_cat_03"))
                cand += CAT_ITEMS.get(key, [])[:50]
    cand += [x for x, _ in POP.most_common(250)]
    cand = [x for x in unique_top(cand, max_items) if x not in set(hist)]
    return cand


def rank_in(arr, item):
    try:
        return arr.index(item) + 1
    except ValueError:
        return 999


def features(uid, hist, bucket, item, preds):
    pop = POP.get(item, 0)
    last = hist[-1] if hist else None
    trans = TRANS[last].get(item, 0) if last else 0
    cov = 0
    emb_rank = 999
    same_cat = 0
    for h in hist[-5:]:
        cov += COVIS[h].get(item, 0)
        if item in SIM.get(h, []):
            emb_rank = min(emb_rank, SIM[h].index(item) + 1)
        rh = META.get(h)
        ri = META.get(item)
        if rh and ri and (rh.get("i_cat_01"), rh.get("i_cat_02"), rh.get("i_cat_03")) == (
            ri.get("i_cat_01"),
            ri.get("i_cat_02"),
            ri.get("i_cat_03"),
        ):
            same_cat = 1
    vals = [
        math.log1p(pop),
        math.log1p(trans),
        math.log1p(cov),
        1.0 / emb_rank if emb_rank < 999 else 0.0,
        same_cat,
        len(hist),
        1 if bucket == "empty" else 0,
        1 if bucket == "len1" else 0,
        1 if bucket == "len2_3" else 0,
        1 if bucket == "len4p" else 0,
    ]
    for model in ["v15", "v20", "v21", "v25", "v26", "v27"]:
        arr = preds.get(model, {}).get(uid, [])
        r = rank_in(arr, item)
        vals.extend([1.0 / r if r < 999 else 0.0, 1 if r <= 10 else 0])
    return vals


def build_train_matrix(train, preds, buckets, neg_per_row=24, limit_rows=None):
    rows = train if limit_rows is None else train.sample(min(limit_rows, len(train)), random_state=20260703)
    X, y, groups = [], [], []
    for _, r in rows.iterrows():
        bucket = r["bucket"]
        if bucket not in buckets:
            continue
        uid, hist, target = str(r["uid"]), r["hist_items"], str(r["target_iid"])
        pool = candidate_pool(uid, hist, target=target, max_items=160)
        neg = [x for x in pool if x != target][:neg_per_row]
        items = [target] + neg
        for item in items:
            X.append(features(uid, hist, bucket, item, preds))
            y.append(1 if item == target else 0)
        groups.append(len(items))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), groups


def train_model(mode, X, y):
    if mode == "lgbm_cls":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.035,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary",
            random_state=20260703,
            n_jobs=8,
            verbose=-1,
        )
        model.fit(X, y)
        return lambda Z: model.predict_proba(Z)[:, 1]
    if mode == "xgb_cls":
        import xgboost as xgb

        model = xgb.XGBClassifier(
            n_estimators=450,
            max_depth=6,
            learning_rate=0.035,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            tree_method="hist",
            random_state=20260703,
            n_jobs=8,
            eval_metric="logloss",
        )
        model.fit(X, y)
        return lambda Z: model.predict_proba(Z)[:, 1]
    if mode == "cat_cls":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(iterations=450, depth=6, learning_rate=0.045, loss_function="Logloss", verbose=False, random_seed=20260703)
        model.fit(X, y)
        return lambda Z: model.predict_proba(Z)[:, 1]
    if mode == "torch_mlp":
        import torch
        import torch.nn as nn

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        mu = X.mean(axis=0, keepdims=True)
        sigma = X.std(axis=0, keepdims=True) + 1e-6
        Xn = (X - mu) / sigma
        xt = torch.tensor(Xn, dtype=torch.float32, device=device)
        yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, device=device)
        model = nn.Sequential(nn.Linear(X.shape[1], 96), nn.ReLU(), nn.Dropout(0.1), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 1)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([12.0], device=device))
        bs = 8192
        for epoch in range(8):
            perm = torch.randperm(len(xt), device=device)
            for i in range(0, len(xt), bs):
                idx = perm[i : i + bs]
                loss = loss_fn(model(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        def pred(Z):
            Zn = (Z - mu) / sigma
            with torch.no_grad():
                out = torch.sigmoid(model(torch.tensor(Zn, dtype=torch.float32, device=device))).cpu().numpy().ravel()
            return out

        return pred
    raise ValueError(mode)


def score_test(test_df, preds, buckets, predictor, anchor_lock=1, max_items=180, max_top3_per_bucket=-1):
    out_rows = []
    top3_counts = Counter()
    for _, r in test_df.iterrows():
        uid, hist, bucket, anchor = str(r["uid"]), r["hist_items"], r["bucket"], list(r["anchor_items"])
        if bucket not in buckets:
            out_rows.append({"uid": uid, "prediction": ",".join(anchor)})
            continue
        pool = candidate_pool(uid, hist, anchor=anchor, max_items=max_items)
        X = np.asarray([features(uid, hist, bucket, item, preds) for item in pool], dtype=np.float32)
        scores = predictor(X)
        ranked = [x for _, x in sorted(zip(scores, pool), reverse=True)]
        items = unique_top(anchor[:anchor_lock] + ranked + anchor, 10)
        if items[:3] != anchor[:3]:
            if max_top3_per_bucket >= 0 and top3_counts[bucket] >= max_top3_per_bucket:
                items = unique_top(anchor[:3] + ranked + anchor, 10)
            else:
                top3_counts[bucket] += 1
        out_rows.append({"uid": uid, "prediction": ",".join(items)})
    return pd.DataFrame(out_rows)


def audit(base, pred):
    tmp = base.merge(pred, on="uid")
    tmp["cand_items"] = tmp["prediction"].apply(parse_items)
    rows = []
    for k in [1, 3, 10]:
        tmp[f"top{k}"] = [int(a[:k] != b[:k]) for a, b in zip(tmp["anchor_items"], tmp["cand_items"])]
    for bucket, part in [("all", tmp)] + list(tmp.groupby("bucket")):
        rows.append(
            {
                "bucket": bucket,
                "rows": int(len(part)),
                "top1_changed": int(part["top1"].sum()),
                "top3_changed": int(part["top3"].sum()),
                "top10_changed": int(part["top10"].sum()),
                "top3_rate": float(part["top3"].mean()),
                "top10_rate": float(part["top10"].mean()),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--buckets", default="empty,len1,len2_3")
    ap.add_argument("--outdir", default="logs/a2_parallel/learned_ranker_20260703")
    ap.add_argument("--limit-rows", type=int, default=40000)
    ap.add_argument("--neg", type=int, default=24)
    ap.add_argument("--anchor-lock", type=int, default=1)
    ap.add_argument("--max-top3-per-bucket", type=int, default=-1)
    args = ap.parse_args()
    started = time.time()
    cap_suffix = "all" if args.max_top3_per_bucket < 0 else f"cap{args.max_top3_per_bucket}"
    outdir = ROOT / args.outdir / f"{args.mode}_{args.buckets.replace(',', '_')}_lock{args.anchor_lock}_{cap_suffix}"
    outdir.mkdir(parents=True, exist_ok=True)
    train, test_df, item = load_data()
    preds = load_existing_preds()
    global POP, TRANS, COVIS, SIM, META, CAT_ITEMS
    POP, TRANS, COVIS, SIM, META, CAT_ITEMS = build_sources(train, item)
    buckets = set(args.buckets.split(","))
    X, y, groups = build_train_matrix(train, preds, buckets, neg_per_row=args.neg, limit_rows=args.limit_rows)
    predictor = train_model(args.mode, X, y)
    pred = score_test(
        test_df,
        preds,
        buckets,
        predictor,
        anchor_lock=args.anchor_lock,
        max_top3_per_bucket=args.max_top3_per_bucket,
    )
    csv_path = outdir / "A2_candidate.csv"
    pred.to_csv(csv_path, index=False)
    rows = audit(test_df, pred)
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": args.mode,
        "buckets": sorted(buckets),
        "train_samples": int(len(y)),
        "positive_rate": float(y.mean()),
        "anchor_lock": args.anchor_lock,
        "max_top3_per_bucket": args.max_top3_per_bucket,
        "csv": str(csv_path.relative_to(ROOT)),
        "bucket_rows": rows,
        "runtime_seconds": round(time.time() - started, 3),
    }
    (outdir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
