"""
V5: Full production pipeline + GRU4Rec adaptive fusion.
Step 1: Run production pipeline (CPU) → base predictions
Step 2: Train GRU4Rec (GPU) → fuse with adaptive weights
Output: submission/A2_v5.csv + prediction_v5.zip
"""
from __future__ import annotations

import csv
import math
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Step 1: Run production pipeline (CPU, ~75 min)
print("=== Step 1: Production pipeline ===", flush=True)
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only for pipeline

from afac2026.recommendation import run_recommendation

base_csv = ROOT / "submission" / "A2_base_v5.csv"
prod_result = run_recommendation(
    str(ROOT / "data" / "A推荐"),
    str(base_csv),
    str(ROOT / "logs" / "trajectory_v5.json"),
)
print(f"Pipeline done. Config: {prod_result['best_config']['predictor']}", flush=True)

# Read base predictions
base_preds: dict[str, list[str]] = {}
with open(base_csv, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        base_preds[row["uid"]] = row["prediction"].split(",")
print(f"Base predictions: {len(base_preds)} users", flush=True)

# Step 2: GRU4Rec (GPU accelerated)
print("\n=== Step 2: GRU4Rec ===", flush=True)
# Remove CPU override for GPU
del os.environ["CUDA_VISIBLE_DEVICES"]
os.environ["CUDA_VISIBLE_DEVICES"] = "7" if "CUDA_VISIBLE_DEVICES" not in os.environ else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel("ERROR")

from afac2026.recommendation import (
    _split_seq, _build_models, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _augment_sparse_training,
)
from sklearn.preprocessing import OneHotEncoder

data_dir = Path("data/A推荐")
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")
item = pd.read_csv(data_dir / "item.csv")
user = pd.read_csv(data_dir / "user.csv")
user_cols = [c for c in user.columns if c != "uid"]
target_items = set(train["target_iid"].astype(str))

ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}
MAX_LEN, EMBED_DIM, GRU_UNITS = 50, 64, 64

# Item map
all_iids = sorted(item["iid"].astype(str).tolist())
iid_to_idx = {"__pad__": 0}; idx_to_iid = {0: "__pad__"}
for idx, iid in enumerate(all_iids, start=1):
    iid_to_idx[iid] = idx; idx_to_iid[idx] = iid
vocab_size = len(iid_to_idx)
target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

def prep_seq(frame):
    X = np.zeros((len(frame), MAX_LEN), dtype=np.int32)
    for i, row in enumerate(frame.itertuples(index=False)):
        raw = _split_seq(row.item_seq_raw)
        if raw:
            seq = [iid_to_idx.get(iid, 0) for iid in raw[-MAX_LEN:]]
            X[i, :len(seq)] = seq
    return X

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
ohe.fit(user[user_cols])
def enc_u(frame): return ohe.transform(frame[user_cols])

# Train GRU4Rec
print("Training GRU4Rec...", flush=True)
aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
X_seq = prep_seq(aug_train)
X_feat = enc_u(aug_train.merge(user, on="uid", how="left"))
y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)

item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM)
si = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
se = item_emb(si)
bg = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(se)
fi = keras.Input(shape=(X_feat.shape[1],), dtype=tf.float32)
fd = layers.Dense(32, activation="relu")(fi)
co = layers.Concatenate()([bg, fd])
x = layers.Dense(64, activation="relu")(co)
fe = layers.Dense(EMBED_DIM)(x)
ne = keras.layers.UnitNormalization(axis=1)(fe)
scores = layers.Dense(units=vocab_size, use_bias=False)(ne)
model = keras.Model(inputs=[si, fi], outputs=scores)
model.compile(optimizer=keras.optimizers.Adam(0.001),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
print("GRU4Rec trained!", flush=True)

# Predict for test
test_user = test.merge(user, on="uid", how="left")
X_test_seq = prep_seq(test_user)
X_test_feat = enc_u(test_user)
logits = model.predict([X_test_seq, X_test_feat], verbose=0, batch_size=256)

def bucket(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"

# Fuse: base predictions (with cold LR + seq XGB) + GRU adaptive
out_path = ROOT / "submission" / "A2_v5.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["uid", "prediction"])
    for i, row in enumerate(test_user.itertuples(index=False)):
        base = base_preds.get(row.uid, [])
        bkt = bucket(row.item_seq_raw)
        gw = ADAPTIVE_WEIGHTS.get(bkt, 0.0)
        if bkt != "empty" and gw > 0:
            gs = {tidx: logits[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scnt = Counter()
            for rk, iid in enumerate(base, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            for rk, iid in enumerate(gp, 1): scnt[iid] += gw / math.log2(rk + 1)
            pred10 = [iid for iid, _ in scnt.most_common(10)]
        else:
            pred10 = base[:10]
        writer.writerow([row.uid, ",".join(pred10)])

print(f"Saved: {out_path}", flush=True)

# Zip
zip_path = ROOT / "submission" / "prediction_v5.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(ROOT / "submission" / "A1.csv", arcname="A1.csv")
    zf.write(out_path, arcname="A2.csv")
print(f"Zipped: {zip_path}", flush=True)

import subprocess
r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_submission.py")], capture_output=True, text=True)
print(r.stdout.strip(), flush=True)
