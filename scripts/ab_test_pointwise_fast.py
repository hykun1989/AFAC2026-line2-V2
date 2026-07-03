"""Quick A/B: pointwise XGB vs multi-class XGB for cold-start only."""
from __future__ import annotations
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

DATA = Path("data/A推荐")
train = pd.read_csv(DATA / "train.csv")
item = pd.read_csv(DATA / "item.csv")
user = pd.read_csv(DATA / "user.csv")

# Load test to get the real cold-start distribution
test = pd.read_csv(DATA / "test.csv")
test_lengths = test["item_seq_raw"].fillna("").map(lambda v: 0 if str(v).strip() == "" else len(str(v).split(",")))
print(f"Test zero-history users: {(test_lengths == 0).sum()} / {len(test)}")

# Build training set using ALL train data (not split, we just want cold-start eval)
user_cols = [c for c in user.columns if c != "uid"]
item_cols = [c for c in item.columns if c != "iid"]
all_cols = user_cols + item_cols
target_items = sorted(train["target_iid"].unique())

train_user = train.merge(user, on="uid", how="left")
rng = np.random.default_rng(2026)

# --- Pointwise: build pairs ---
neg_per_pos = 5
neg_data = []
for uid, grp in train_user.groupby("uid"):
    targets = set(grp["target_iid"])
    candidates = [t for t in target_items if t not in targets]
    n = min(neg_per_pos, len(candidates))
    if n == 0: continue
    negs = rng.choice(candidates, size=n, replace=False)
    uf = [str(grp.iloc[0][c]) for c in user_cols]
    for ni in negs:
        ir = item[item["iid"] == ni]
        if ir.empty: continue
        neg_data.append(uf + [str(ir[c].iloc[0]) for c in item_cols] + [0])

pos_data = []
for r in train_user.itertuples(index=False):
    ir = item[item["iid"] == r.target_iid]
    if ir.empty: continue
    pos_data.append([str(getattr(r, c)) for c in user_cols] + [str(ir[c].iloc[0]) for c in item_cols] + [1])

all_data = np.array(pos_data + neg_data)
pw_df = pd.DataFrame(all_data[:, :-1], columns=all_cols)
pw_y = all_data[:, -1].astype(np.float32)
print(f"Pointwise train: {len(pw_df)} rows ({pw_y.sum():.0f} pos / {len(pw_y)-pw_y.sum():.0f} neg)")

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_pw = enc.fit_transform(pw_df.astype(str)).astype(np.float32)
pw_model = xgb.XGBClassifier(objective="binary:logistic", n_estimators=200, max_depth=4,
    learning_rate=0.05, subsample=0.9, colsample_bytree=0.85, tree_method="hist", n_jobs=4, random_state=2026)
pw_model.fit(x_pw, pw_y, verbose=False)

# --- Multi-class ---
mc_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_mc = mc_enc.fit_transform(train_user[user_cols].astype(str)).astype(np.float32)
mc_le = LabelEncoder()
y_mc = mc_le.fit_transform(train_user["target_iid"].astype(str))
mc_model = xgb.XGBClassifier(objective="multi:softprob", num_class=len(mc_le.classes_),
    n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.85,
    tree_method="hist", n_jobs=4, random_state=2026)
mc_model.fit(x_mc, y_mc, verbose=False)
print(f"Multi-class train: {len(x_mc)} rows, {len(mc_le.classes_)} classes")

# --- Eval on ALL zero-history test users ---
test_user = test.merge(user, on="uid", how="left")
cold_test = test_user[test["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
print(f"\nZero-history test users: {len(cold_test)}")

def eval_pointwise(df):
    ndcg = []
    for r in df.itertuples(index=False):
        uf = [str(getattr(r, c)) for c in user_cols]
        scores = []
        for tid in target_items:
            ir = item[item["iid"] == tid]
            if ir.empty: continue
            feats = pd.DataFrame([uf + [str(ir[c].iloc[0]) for c in item_cols]], columns=all_cols)
            x = enc.transform(feats.astype(str)).astype(np.float32)
            proba = pw_model.predict_proba(x)[0, 1]
            scores.append((tid, proba))
        scores.sort(key=lambda x: -x[1])
        pred = [s[0] for s in scores[:10]]
        if hasattr(r, 'target_iid'):
            try:
                rank = pred.index(r.target_iid) + 1
                ndcg.append(1.0 / math.log2(rank + 1))
            except: ndcg.append(0.0)
    return float(np.mean(ndcg)) if ndcg else 0.0, None

def eval_multiclass(df):
    ndcg = []
    for r in df.itertuples(index=False):
        uf = pd.DataFrame([[str(getattr(r, c)) for c in user_cols]], columns=user_cols)
        x = mc_enc.transform(uf.astype(str)).astype(np.float32)
        proba = mc_model.predict_proba(x)[0]
        top = np.argsort(proba)[-10:][::-1]
        pred = mc_le.inverse_transform(top).tolist()
        if hasattr(r, 'target_iid'):
            try:
                rank = pred.index(r.target_iid) + 1
                ndcg.append(1.0 / math.log2(rank + 1))
            except: ndcg.append(0.0)
    return float(np.mean(ndcg)) if ndcg else 0.0

# Cold-test doesn't have target_iid (it's from test set), so we validate on the validation set
# Use a proper validation with known targets
rng2 = np.random.default_rng(2026)
val_mask = np.zeros(len(train), dtype=bool)
val_mask[rng2.choice(len(train), size=max(800, int(len(train) * 0.04)), replace=False)] = True
v_train = train.loc[~val_mask].reset_index(drop=True)
v_valid = train.loc[val_mask].reset_index(drop=True)
v_valid_user = v_valid.merge(user, on="uid", how="left")

# Only use train data up to this point for multi-class model (retrain)
vt_user = v_train.merge(user, on="uid", how="left")

# Multi-class on v_train
mc_enc2 = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_mc2 = mc_enc2.fit_transform(vt_user[user_cols].astype(str)).astype(np.float32)
mc_le2 = LabelEncoder()
y_mc2 = mc_le2.fit_transform(vt_user["target_iid"].astype(str))
mc2 = xgb.XGBClassifier(objective="multi:softprob", num_class=len(mc_le2.classes_),
    n_estimators=200, max_depth=4, learning_rate=0.05, tree_method="hist", n_jobs=4, random_state=2026)
mc2.fit(x_mc2, y_mc2, verbose=False)

# Pointwise on v_train
neg_data = []; pos_data = []
targets2 = sorted(v_train["target_iid"].unique())
for uid, grp in vt_user.groupby("uid"):
    tset = set(grp["target_iid"])
    cand = [t for t in targets2 if t not in tset]
    n = min(5, len(cand))
    if n == 0: continue
    negs = rng2.choice(cand, size=n, replace=False)
    uf = [str(grp.iloc[0][c]) for c in user_cols]
    for ni in negs:
        ir = item[item["iid"] == ni]
        if ir.empty: continue
        neg_data.append(uf + [str(ir[c].iloc[0]) for c in item_cols] + [0])
for r in vt_user.itertuples(index=False):
    ir = item[item["iid"] == r.target_iid]
    if ir.empty: continue
    pos_data.append([str(getattr(r, c)) for c in user_cols] + [str(ir[c].iloc[0]) for c in item_cols] + [1])

ad = np.array(pos_data + neg_data)
pw_df2 = pd.DataFrame(ad[:, :-1], columns=all_cols)
pw_y2 = ad[:, -1].astype(np.float32)
enc2 = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
x_pw2 = enc2.fit_transform(pw_df2.astype(str)).astype(np.float32)
pw2 = xgb.XGBClassifier(objective="binary:logistic", n_estimators=200, max_depth=4,
    learning_rate=0.05, tree_method="hist", n_jobs=4, random_state=2026)
pw2.fit(x_pw2, pw_y2, verbose=False)

# Eval on cold-start validation users
vcold = v_valid_user[v_valid_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
print(f"Cold validation users: {len(vcold)}")

if len(vcold) > 0:
    pw_ndcg = []; mc_ndcg = []
    for r in vcold.itertuples(index=False):
        uf = [str(getattr(r, c)) for c in user_cols]

        # Pointwise
        scores = []
        for tid in targets2:
            ir = item[item["iid"] == tid]
            if ir.empty: continue
            f = pd.DataFrame([uf + [str(ir[c].iloc[0]) for c in item_cols]], columns=all_cols)
            x = enc2.transform(f.astype(str)).astype(np.float32)
            p = pw2.predict_proba(x)[0, 1]
            scores.append((tid, p))
        scores.sort(key=lambda x: -x[1])
        pred = [s[0] for s in scores[:10]]
        try:
            rank = pred.index(r.target_iid) + 1
            pw_ndcg.append(1.0 / math.log2(rank + 1))
        except: pw_ndcg.append(0.0)

        # Multi-class
        uf2 = pd.DataFrame([[str(getattr(r, c)) for c in user_cols]], columns=user_cols)
        x2 = mc_enc2.transform(uf2.astype(str)).astype(np.float32)
        proba = mc2.predict_proba(x2)[0]
        top = np.argsort(proba)[-10:][::-1]
        pred2 = mc_le2.inverse_transform(top).tolist()
        try:
            rank = pred2.index(r.target_iid) + 1
            mc_ndcg.append(1.0 / math.log2(rank + 1))
        except: mc_ndcg.append(0.0)

    print(f"\nPointwise XGB (binary:logistic + item features):  {np.mean(pw_ndcg):.5f}")
    print(f"Multi-class XGB (softmax, user features only):    {np.mean(mc_ndcg):.5f}")
    print(f"Difference: {np.mean(pw_ndcg) - np.mean(mc_ndcg):+.5f}")

# Also test on ALL validation users
print(f"\n=== All validation users: {len(v_valid_user)} ===")
pw_all = []; mc_all = []
for r in v_valid_user.itertuples(index=False):
    uf = [str(getattr(r, c)) for c in user_cols]
    scores = []
    for tid in targets2:
        ir = item[item["iid"] == tid]
        if ir.empty: continue
        f = pd.DataFrame([uf + [str(ir[c].iloc[0]) for c in item_cols]], columns=all_cols)
        x = enc2.transform(f.astype(str)).astype(np.float32)
        p = pw2.predict_proba(x)[0, 1]
        scores.append((tid, p))
    scores.sort(key=lambda x: -x[1])
    pred = [s[0] for s in scores[:10]]
    try:
        rank = pred.index(r.target_iid) + 1
        pw_all.append(1.0 / math.log2(rank + 1))
    except: pw_all.append(0.0)

    uf2 = pd.DataFrame([[str(getattr(r, c)) for c in user_cols]], columns=user_cols)
    x2 = mc_enc2.transform(uf2.astype(str)).astype(np.float32)
    proba = mc2.predict_proba(x2)[0]
    top = np.argsort(proba)[-10:][::-1]
    pred2 = mc_le2.inverse_transform(top).tolist()
    try:
        rank = pred2.index(r.target_iid) + 1
        mc_all.append(1.0 / math.log2(rank + 1))
    except: mc_all.append(0.0)

print(f"Pointwise:  {np.mean(pw_all):.5f}")
print(f"Multi-class:{np.mean(mc_all):.5f}")
print(f"Difference: {np.mean(pw_all) - np.mean(mc_all):+.5f}")
