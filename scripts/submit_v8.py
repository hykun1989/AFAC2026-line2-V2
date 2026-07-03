"""
V8: Production pipeline + GRU4Rec + Ensemble Student Distillation (5 models).
Cold-start: 5-student ensemble (hidden=256) → 0.4587 cold NDCG.
"""
import csv, math, os, sys, pickle, zipfile
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afac2026.recommendation import (
    _split_seq, _build_models, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _augment_sparse_training,
    _fit_cold_start_classifier, _fit_cold_start_xgb, _fit_sequence_xgb_classifier,
    _cold_start_predictions, _cold_start_xgb_predictions, _sequence_xgb_predictions,
    _fuse_ranked_lists,
)
from sklearn.preprocessing import OneHotEncoder

ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}
BEST_CONFIG = {
    "predictor": "sequence_xgb_plus_cold_lr_xgb_ranker", "top_k": 10,
    "cold_start_classifier": True, "sequence_xgb_classifier": True,
    "sequence_xgb_aug_seeds": [2026, 19], "sequence_xgb_weights": [0.2, 0.2],
    "midpop_tail_insert": True,
    "weights": {"cold": {"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0},"history":{"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}},
}

def bucket(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "": return "empty"
    n = len(_split_seq(raw_str)); return "len1" if n==1 else "len2_3" if n<=3 else "len4p"

def main():
    data_dir = Path("data/rec_data")
    train = pd.read_csv(data_dir/"train.csv"); test = pd.read_csv(data_dir/"test.csv")
    item = pd.read_csv(data_dir/"item.csv"); user = pd.read_csv(data_dir/"user.csv")
    user_cols = [c for c in user.columns if c!="uid"]
    target_items = set(train["target_iid"].astype(str))

    # Step 1: Production pipeline
    print("=== Step 1: Production pipeline ===", flush=True)
    models = _build_models(train,user,item)
    bridge = _build_item_feature_bridge(train,item)
    models["feature_bridge"] = _build_feature_bridge_index(item,bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]; models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid,_ in models["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)
    all_items = item["iid"].tolist()

    cold_model = _fit_cold_start_classifier(train,user,all_items)
    cold_xgb_model = _fit_cold_start_xgb(train,user)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(train,test,aug_seed,repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier(seq_train,user,item))

    test_user = test.merge(user,on="uid",how="left")
    empty_users = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip()==""]
    cold_preds = _cold_start_predictions(cold_model,empty_users,100) if not empty_users.empty else {}
    cold_xgb_p = _cold_start_xgb_predictions(cold_xgb_model,empty_users,100) if not empty_users.empty else {}
    non_empty = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip()!=""]
    seq_preds_list = []
    if not non_empty.empty:
        seq_preds_list = [_sequence_xgb_predictions(mp,non_empty,user,item,100) for mp in sequence_models]

    base_preds = {}
    for row in test_user.itertuples(index=False):
        w = BEST_CONFIG["weights"]
        rp = _score_user(row,models,item,item_index,top_items,100,w)
        if row.uid in cold_preds:
            ranked = [(cold_preds[row.uid],1.5),(rp,1.0)]
            if row.uid in cold_xgb_p: ranked.append((cold_xgb_p[row.uid],1.2))
            base_preds[row.uid] = _fuse_ranked_lists(ranked,10)
        elif seq_preds_list and row.uid in seq_preds_list[0]:
            ranked = [(rp,1.0)]
            for sp,sw in zip(seq_preds_list,BEST_CONFIG["sequence_xgb_weights"]):
                if sw: ranked.append((sp[row.uid],sw))
            base_preds[row.uid] = _fuse_ranked_lists(ranked,10)
        else: base_preds[row.uid] = rp[:10]
    print(f"  Base predictions: {len(base_preds)}", flush=True)

    # Step 2: Load ensemble student (5 models)
    print("\n=== Step 2: Ensemble student (5 models) ===", flush=True)
    import torch, torch.nn as nn
    ohe = OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    ohe.fit(user[user_cols])
    input_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    target_ids = sorted(target_items)

    class StudentNet(nn.Module):
        def __init__(self,inp_dim,num_targs,hidden=256):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(inp_dim,hidden),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hidden,hidden//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hidden//2,num_targs))
        def forward(self,x): return self.net(x)

    devices = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dicts = torch.load(str(ROOT/"models"/"student_ensemble.pt"),map_location="cpu",weights_only=True)
    students = []
    for sd in state_dicts:
        s = StudentNet(input_dim,len(target_ids),hidden=256)
        s.load_state_dict(sd)
        s.to(devices).eval()
        students.append(s)
    print(f"  Loaded {len(students)} student models", flush=True)

    def enc_u(frame): return ohe.transform(frame[user_cols])

    # Predict for cold users
    student_preds_for = {}
    empty_users_df = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip()==""]
    if not empty_users_df.empty:
        X_stu = torch.from_numpy(enc_u(empty_users_df)).float().to(devices)
        all_probs = []
        with torch.no_grad():
            for s in students:
                logits = s(X_stu).cpu().numpy()
                exp_s = np.exp(logits - logits.max(axis=1,keepdims=True))
                all_probs.append(exp_s / exp_s.sum(axis=1,keepdims=True))
        ensemble_probs = np.mean(all_probs,axis=0)
        for idx,row in enumerate(empty_users_df.itertuples(index=False)):
            top10_idx = np.argsort(ensemble_probs[idx])[-10:][::-1]
            student_preds_for[row.uid] = [target_ids[i] for i in top10_idx]
    print(f"  Student predictions: {len(student_preds_for)} cold users", flush=True)

    # Step 3: GRU4Rec
    print("\n=== Step 3: GRU4Rec ===", flush=True)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")

    MAX_LEN,EMBED_DIM,GRU_UNITS = 50,64,64
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__":0}; idx_to_iid = {0:"__pad__"}
    for idx,iid in enumerate(all_iids,start=1): iid_to_idx[iid]=idx; idx_to_iid[idx]=iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    def prep_seq(frame):
        X=np.zeros((len(frame),MAX_LEN),dtype=np.int32)
        for i,row in enumerate(frame.itertuples(index=False)):
            raw=_split_seq(row.item_seq_raw)
            if raw: seq=[iid_to_idx.get(iid,0) for iid in raw[-MAX_LEN:]]; X[i,:len(seq)]=seq
        return X

    aug_train = _augment_sparse_training(train,test,2026,repeats=2)
    X_seq=prep_seq(aug_train); X_feat=enc_u(aug_train.merge(user,on="uid",how="left"))
    y=np.array([iid_to_idx.get(str(t),0) for t in aug_train["target_iid"]],dtype=np.int32)
    item_emb=layers.Embedding(input_dim=vocab_size,output_dim=EMBED_DIM)
    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32); se=item_emb(si)
    bg=layers.Bidirectional(layers.GRU(GRU_UNITS,return_sequences=False))(se)
    fi=keras.Input(shape=(input_dim,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co)
    fe=layers.Dense(EMBED_DIM)(x); ne=keras.layers.UnitNormalization(axis=1)(fe)
    scores=layers.Dense(units=vocab_size,use_bias=False)(ne)
    gru_model=keras.Model(inputs=[si,fi],outputs=scores)
    gru_model.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gru_model.fit([X_seq,X_feat],y,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    print("  GRU4Rec trained!",flush=True)

    X_test_seq=prep_seq(test_user); X_test_feat=enc_u(test_user)
    logits=gru_model.predict([X_test_seq,X_test_feat],verbose=0,batch_size=256)

    # Step 4: Fuse
    print("\n=== Step 4: Fuse ===", flush=True)
    out_path=ROOT/"submission"/"A2_v8.csv"
    with open(out_path,"w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(["uid","prediction"])
        for i,row in enumerate(test_user.itertuples(index=False)):
            bkt=bucket(row.item_seq_raw); base=base_preds.get(row.uid,[])
            if bkt=="empty" and row.uid in student_preds_for:
                sp=student_preds_for[row.uid]
                scnt=Counter()
                for rk,iid in enumerate(base,1): scnt[iid]+=1.0/math.log2(rk+1)
                for rk,iid in enumerate(sp,1): scnt[iid]+=5.0/math.log2(rk+1)
                pred10=[iid for iid,_ in scnt.most_common(10)]
            elif bkt!="empty":
                gw=ADAPTIVE_WEIGHTS.get(bkt,1.0)
                gs={tidx:logits[i][tidx] for tidx in target_indices}
                gp=[idx_to_iid[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,iid in enumerate(base,1): scnt[iid]+=1.0/math.log2(rk+1)
                for rk,iid in enumerate(gp,1): scnt[iid]+=gw/math.log2(rk+1)
                pred10=[iid for iid,_ in scnt.most_common(10)]
            else: pred10=base[:10]
            writer.writerow([row.uid,",".join(pred10)])

    print(f"Saved: {out_path}",flush=True)
    zip_path=ROOT/"submission"/"prediction_v8.zip"
    with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT/"submission"/"A1.csv",arcname="A1.csv")
        zf.write(out_path,arcname="A2.csv")
    print(f"Zipped: {zip_path}",flush=True)
    import subprocess
    r=subprocess.run([sys.executable,str(ROOT/"scripts"/"validate_submission.py")],capture_output=True,text=True)
    print(r.stdout.strip(),flush=True)

if __name__=="__main__": main()
