"""Clean A/B test: pointwise XGB vs multiclass XGB, cold-start only."""
from __future__ import annotations
import sys, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

DATA = Path(__file__).resolve().parents[1] / "data" / "A推荐"
train = pd.read_csv(DATA / "train.csv")
item = pd.read_csv(DATA / "item.csv")
user = pd.read_csv(DATA / "user.csv")

user_cols = [c for c in user.columns if c != "uid"]
item_cols = [c for c in item.columns if c != "iid"]
all_cols = user_cols + item_cols

# Validation split
rng = np.random.default_rng(2026)
val_mask = np.zeros(len(train), dtype=bool)
val_mask[rng.choice(len(train), size=max(800, int(len(train) * 0.04)), replace=False)] = True
v_train = train.loc[~val_mask].reset_index(drop=True)
v_valid = train.loc[val_mask].reset_index(drop=True)
targets = sorted(v_train["target_iid"].unique())

v_train_user = v_train.merge(user, on="uid", how="left")
v_valid_user = v_valid.merge(user, on="uid", how="left")

# --- Build pointwise training data ---
neg_per_pos = 5
neg_rows, pos_rows = [], []
for uid, grp in v_train_user.groupby("uid"):
    tset = set(grp["target_iid"])
    cand = [t for t in targets if t not in tset]
    n = min(neg_per_pos, len(cand))
    if n == 0: continue
    negs = rng.choice(cand, size=n, replace=False)
    uf = [str(grp.iloc[0][c]) for c in user_cols]
    for ni in negs:
        ir = item[item["iid"] == ni]
        if ir.empty: continue
        neg_rows.append(uf + [str(ir[c].iloc[0]) for c in item_cols] + [0])
    if n > 0 and not pos_rows:
        pass
for r in v_train_user.itertuples(index=False):
    ir = item[item["iid"] == r.target_iid]
    if ir.empty: continue
    pos_rows.append([str(getattr(r, c)) for c in user_cols] +
                     [str(ir[c].iloc[0]) for c in item_cols] + [1])

ad = np.array(pos_rows + neg_rows)
pw_df = pd.DataFrame(ad[:, :-1], columns=all_cols)
pw_y = ad[:, -1].astype(np.float32)
print(f"Pointwise train: {len(pw_df)} ({pw_y.sum():.0f}+/{len(pw_y)-pw_y.sum():.0f}-)")

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_pw = enc.fit_transform(pw_df.astype(str)).astype(np.float32)
pw = xgb.XGBClassifier(objective="binary:logistic", n_estimators=200, max_depth=4,
    learning_rate=0.05, subsample=0.9, colsample_bytree=0.85,
    tree_method="hist", n_jobs=4, random_state=2026)
pw.fit(X_pw, pw_y, verbose=False)

# --- Multi-class ---
mc_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X_mc = mc_enc.fit_transform(v_train_user[user_cols].astype(str)).astype(np.float32)
mc_le = LabelEncoder()
y_mc = mc_le.fit_transform(v_train_user["target_iid"].astype(str))
mc = xgb.XGBClassifier(objective="multi:softprob", num_class=len(mc_le.classes_),
    n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.85,
    tree_method="hist", n_jobs=4, random_state=2026)
mc.fit(X_mc, y_mc, verbose=False)
print(f"Multi-class train: {len(X_mc)} rows, {len(mc_le.classes_)} classes")

# --- Eval on cold-start only ---
cold = v_valid_user[v_valid_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
print(f"\nCold-start users: {len(cold)}")

if len(cold) > 0:
    pw_scores, mc_scores = [], []
    for r in cold.itertuples(index=False):
        uf = [str(getattr(r, c)) for c in user_cols]

        # Pointwise
        pw_preds = []
        for tid in targets:
            ir = item[item["iid"] == tid]
            if ir.empty: continue
            inp = pd.DataFrame([uf + [str(ir[c].iloc[0]) for c in item_cols]], columns=all_cols)
            prob = pw.predict_proba(enc.transform(inp.astype(str)).astype(np.float32))[0, 1]
            pw_preds.append((tid, prob))
        pw_preds.sort(key=lambda x: -x[1])
        pw_top = [t for t, _ in pw_preds[:10]]
        try:
            pw_scores.append(1.0 / math.log2(pw_top.index(r.target_iid) + 2))
        except ValueError:
            pw_scores.append(0.0)

        # Multi-class
        inp = pd.DataFrame([uf], columns=user_cols)
        proba = mc.predict_proba(mc_enc.transform(inp.astype(str)).astype(np.float32))[0]
        top = mc_le.inverse_transform(np.argsort(proba)[-10:][::-1]).tolist()
        try:
            mc_scores.append(1.0 / math.log2(top.index(r.target_iid) + 2))
        except ValueError:
            mc_scores.append(0.0)

    print(f"Pointwise XGB (binary+item_feats):  {np.mean(pw_scores):.5f}")
    print(f"Multi-class XGB (softmax only):     {np.mean(mc_scores):.5f}")
    print(f"Difference: {np.mean(pw_scores) - np.mean(mc_scores):+.5f}")

# All users
print(f"\nAll users ({len(v_valid_user)}):")
pw_all, mc_all = [], []
for r in v_valid_user.itertuples(index=False):
    uf = [str(getattr(r, c)) for c in user_cols]
    pw_preds = []
    for tid in targets:
        ir = item[item["iid"] == tid]
        if ir.empty: continue
        inp = pd.DataFrame([uf + [str(ir[c].iloc[0]) for c in item_cols]], columns=all_cols)
        prob = pw.predict_proba(enc.transform(inp.astype(str)).astype(np.float32))[0, 1]
        pw_preds.append((tid, prob))
    pw_preds.sort(key=lambda x: -x[1])
    pw_top = [t for t, _ in pw_preds[:10]]
    try:
        pw_all.append(1.0 / math.log2(pw_top.index(r.target_iid) + 2))
    except ValueError:
        pw_all.append(0.0)
    inp = pd.DataFrame([uf], columns=user_cols)
    proba = mc.predict_proba(mc_enc.transform(inp.astype(str)).astype(np.float32))[0]
    top = mc_le.inverse_transform(np.argsort(proba)[-10:][::-1]).tolist()
    try:
        mc_all.append(1.0 / math.log2(top.index(r.target_iid) + 2))
    except ValueError:
        mc_all.append(0.0)

print(f"Pointwise:  {np.mean(pw_all):.5f}")
print(f"Multi-class:{np.mean(mc_all):.5f}")
print(f"Difference: {np.mean(pw_all) - np.mean(mc_all):+.5f}")
