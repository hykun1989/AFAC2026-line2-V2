"""A/B test: pointwise XGBoost (binary:logistic) vs multi-class softmax for cold-start.

Pointwise:
  Input: [user_features + item_features] concatenated
  Target: 1 (positive pair) / 0 (negative sampled)
  Model: xgb.XGBClassifier(binary:logistic)
  Inference: predict_proba for each candidate item, take top-10

Multi-class (current):
  Input: [user_features] only
  Target: item_id (235 classes)
  Model: xgb.XGBClassifier(multi:softprob, num_class=235)
  Inference: predict_proba returns 235-dim, take top-10
"""
from __future__ import annotations
import sys, math, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

DATA = Path("data/A推荐")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
item = pd.read_csv(DATA / "item.csv")
user = pd.read_csv(DATA / "user.csv")

# Split validation
rng = np.random.default_rng(2026)
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
inner_train = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)

user_cols = [c for c in user.columns if c != "uid"]
item_cols = [c for c in item.columns if c != "iid"]

# Only use user+item features that exist
cat_user_cols = user_cols  # all 8 u_cat_xx
cat_item_cols = item_cols  # i_cat_01, i_cat_02, i_cat_03, i_bucket_01

target_items = sorted(inner_train["target_iid"].unique())
print(f"Train size: {len(inner_train)}, target items: {len(target_items)}")
print(f"Valid size: {len(valid)}")

# ============================================================
# POINTWISE: build user+item pair training data
# ============================================================
def build_pointwise_data(train_df, user_df, item_df, neg_ratio=10, seed=2026):
    """Build (user_features + item_features, label) pairs."""
    train_user = train_df.merge(user_df, on="uid", how="left")

    rows = []
    labels = []

    # Positive pairs
    for row in train_user.itertuples(index=False):
        uid_feats = [str(getattr(row, c)) for c in cat_user_cols]
        target_item = str(row.target_iid)
        item_row = item_df[item_df["iid"] == target_item]
        if item_row.empty:
            continue
        item_feats = [str(item_row[c].iloc[0]) for c in cat_item_cols]
        rows.append(uid_feats + item_feats)
        labels.append(1)

    # Negative sampling: for each user, sample items they didn't buy
    user_targets = train_user.groupby("uid")["target_iid"].apply(set)
    all_targets = set(train_df["target_iid"].unique())
    rng = np.random.default_rng(seed)

    for uid, targets in user_targets.items():
        candidates = list(all_targets - targets)
        if not candidates:
            continue
        n_neg = min(neg_ratio, len(candidates))
        neg_items = rng.choice(candidates, size=n_neg, replace=False)

        uid_data = train_user[train_user["uid"] == uid].iloc[0]
        uid_feats = [str(getattr(uid_data, c)) for c in cat_user_cols]

        for neg_iid in neg_items:
            item_row = item_df[item_df["iid"] == neg_iid]
            if item_row.empty:
                continue
            item_feats = [str(item_row[c].iloc[0]) for c in cat_item_cols]
            rows.append(uid_feats + item_feats)
            labels.append(0)

    return pd.DataFrame(rows, columns=cat_user_cols + cat_item_cols), np.array(labels)


print("\nBuilding pointwise training data...")
point_df, point_labels = build_pointwise_data(inner_train, user, item, neg_ratio=10)
print(f"Pointwise data: {len(point_df)} rows, {point_labels.sum()} positive, {len(point_labels)-point_labels.sum()} negative")

# Encode
all_cols = cat_user_cols + cat_item_cols
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_point = encoder.fit_transform(point_df[all_cols].astype(str)).astype(np.float32)
y_point = point_labels

# Train pointwise model
pw_model = xgb.XGBClassifier(
    objective="binary:logistic",
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.85,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=4,
    random_state=2026,
)
pw_model.fit(x_point, y_point, verbose=False)

# ============================================================
# MULTI-CLASS (baseline): current approach
# ============================================================
print("\nBuilding multi-class training data...")
train_user = inner_train.merge(user, on="uid", how="left")
mc_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_mc = mc_encoder.fit_transform(train_user[cat_user_cols].astype(str)).astype(np.float32)
label_encoder = LabelEncoder()
y_mc = label_encoder.fit_transform(train_user["target_iid"].astype(str))
print(f"Multi-class data: {len(x_mc)} rows, {len(label_encoder.classes_)} classes")

mc_model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=len(label_encoder.classes_),
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.85,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=4,
    random_state=2026,
)
mc_model.fit(x_mc, y_mc, verbose=False)

# ============================================================
# VALIDATION
# ============================================================
valid_user = valid.merge(user, on="uid", how="left")
target_item_set = set(inner_train["target_iid"].unique())

def pointwise_predict(user_row, model, enc, all_targets, item_df):
    """Score all candidate items for a given user using pointwise model."""
    uid_feats = [str(getattr(user_row, c)) for c in cat_user_cols]
    scores = []
    for tid in all_targets:
        item_row = item_df[item_df["iid"] == tid]
        if item_row.empty:
            scores.append((tid, -999))
            continue
        item_feats = [str(item_row[c].iloc[0]) for c in cat_item_cols]
        features = enc.transform(pd.DataFrame([uid_feats + item_feats], columns=all_cols).astype(str)).astype(np.float32)
        proba = model.predict_proba(features)[0, 1]
        scores.append((tid, proba))
    scores.sort(key=lambda x: -x[1])
    return [t for t, _ in scores[:10]]

def multiclass_predict(user_row, model, enc, label_enc):
    """Score using multi-class softmax."""
    feats = enc.transform(pd.DataFrame([[str(getattr(user_row, c)) for c in cat_user_cols]], columns=cat_user_cols).astype(str)).astype(np.float32)
    proba = model.predict_proba(feats)[0]
    top = np.argsort(proba)[-10:][::-1]
    return label_enc.inverse_transform(top).tolist()


# --- Test on cold-start (zero history) users ---
valid_cold = valid_user[valid_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
print(f"\n=== Cold-start users in validation: {len(valid_cold)} ===")

if len(valid_cold) > 0:
    pw_scores = []
    mc_scores = []

    for row in valid_cold.itertuples(index=False):
        # Pointwise
        pw_pred = pointwise_predict(row, pw_model, encoder, target_item_set, item)
        try:
            rank = pw_pred.index(row.target_iid) + 1
            pw_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            pw_scores.append(0.0)

        # Multi-class
        mc_pred = multiclass_predict(row, mc_model, mc_encoder, label_encoder)
        try:
            rank = mc_pred.index(row.target_iid) + 1
            mc_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            mc_scores.append(0.0)

    print(f"Pointwise XGB (binary:logistic):    NDCG@10 = {np.mean(pw_scores):.5f}")
    print(f"Multi-class XGB (softmax 235cls):   NDCG@10 = {np.mean(mc_scores):.5f}")
    print(f"Improvement: {np.mean(pw_scores) - np.mean(mc_scores):+.5f}")

# --- Test on ALL users ---
print(f"\n=== All users: {len(valid_user)} ===")
pw_all = []
mc_all = []

for row in valid_user.itertuples(index=False):
    pw_pred = pointwise_predict(row, pw_model, encoder, target_item_set, item)
    try:
        rank = pw_pred.index(row.target_iid) + 1
        pw_all.append(1.0 / math.log2(rank + 1))
    except ValueError:
        pw_all.append(0.0)

    mc_pred = multiclass_predict(row, mc_model, mc_encoder, label_encoder)
    try:
        rank = mc_pred.index(row.target_iid) + 1
        mc_all.append(1.0 / math.log2(rank + 1))
    except ValueError:
        mc_all.append(0.0)

print(f"Pointwise XGB (binary:logistic):    NDCG@10 = {np.mean(pw_all):.5f}")
print(f"Multi-class XGB (softmax 235cls):   NDCG@10 = {np.mean(mc_all):.5f}")
print(f"Improvement: {np.mean(pw_all) - np.mean(mc_all):+.5f}")
