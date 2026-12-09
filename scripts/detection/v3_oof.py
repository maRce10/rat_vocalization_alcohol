"""Step C: out-of-fold (OOF) predictions on the TRAINING recordings for a stacked final classifier.
3 folds by recording session. In each fold the detector, the sub-unit CNN and the call CNN are retrained
on the other folds (val sessions for checkpoint / epoch selection) and applied to the held-out fold.
The fold models are also applied to val + test (for an ensemble with the v2 models).
Cached per fold in ~/perch_work/v3/oof_fold{k}.pkl."""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_lib import *
load(globals(), ("train", "val", "test"))
import torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.model_selection import GroupKFold
dev = "cuda"; LAB = sorted(su.subtype.unique())
DET_STEPS = 6000
thr_a, thr_o = 0.6, 0.6   # v2 thresholds (val)

tr_split = split[split.set == "train"].reset_index(drop=True)
folds = list(GroupKFold(3).split(tr_split, groups=tr_split.session))

# manual sub-unit and call windows for all annotated recordings (computed once)
wcache = os.path.join(V3, "manual_windows.pkl")
if os.path.exists(wcache): man, Im, Tm, calls_m, Ic, Tc = pickle.load(open(wcache, "rb"))
else:
    t0 = time.time()
    man = su.copy().reset_index(drop=True); Im, Tm = file_windows(man, **SUB_KW)
    calls_m = gt_calls(split.flac.tolist()).reset_index(drop=True); Ic, Tc = file_windows(calls_m, **CALL_KW)
    pickle.dump((man, Im, Tm, calls_m, Ic, Tc), open(wcache, "wb"), protocol=4)
    print(f"manual windows ({(time.time() - t0) / 60:.1f} min)", flush=True)

def train_detector(train_files, seed):
    torch.manual_seed(seed); r_ = np.random.default_rng(seed)
    tsu = su[su["sound.files"].isin(train_files)]
    ev = [(f, int(time_to_frame(s))) for f, s in zip(tsu["sound.files"], tsu.start)]
    ln = np.array([spec[f].shape[1] for f in train_files], float)
    def batch():
        X = np.zeros((BS, NF, CROP), np.uint8); Yb = np.zeros((BS, 6, CROP), np.uint8)
        for b in range(BS):
            if r_.random() < 0.7:
                f, c = ev[r_.integers(len(ev))]; s0 = c - r_.integers(100, CROP - 100)
            else:
                f = train_files[r_.choice(len(ln), p=ln / ln.sum())]; s0 = r_.integers(0, spec[f].shape[1] - CROP)
            s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Yb[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
        x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Yb).to(dev).float()
        x = torch.roll(x, int(r_.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
        return x.clamp(0, 1), y
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=DET_STEPS); best, state = -1, None
    for step in range(1, DET_STEPS + 1):
        net.train(); x, y = batch()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=POS_W)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if step % 1000 == 0 and step >= 3000:
            vp = {f: predict_file(net, f) for f in files["val"]}; r, *_ = evaluate(vp, files["val"], thr_a, thr_o)
            sc = r["f1"] + r.get("subtype_acc_matched", 0)
            print(f"  det step {step} val F1 {r['f1']:.3f} subtype {r.get('subtype_acc_matched', 0):.3f}", flush=True)
            if sc > best: best, state = sc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); return net

def train_cnn(X, T, y, tr_idx, va_idx, k, epochs, bs, jitter, weighted, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = resnet(k); Xg = torch.from_numpy(X).to(dev); yg = torch.tensor(y, device=dev)
    w = None
    if weighted:
        cnt = np.bincount(y[tr_idx], minlength=k); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=epochs * int(np.ceil(len(tr_idx) / bs)))
    lf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); best, state = -1, None
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; loss = lf(net(make_batch(Xg, T, b, True, jitter)), yg[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        pv = cnn_predict(net, X[va_idx], T[va_idx]).argmax(1); yv = y[va_idx]
        sc = (pv == yv).mean() + (np.mean([np.mean(pv[yv == c] == c) for c in np.unique(yv)]) if weighted else 0)
        if sc > best: best, state = sc, {kk: v.clone() for kk, v in net.state_dict().items()}
    net.load_state_dict(state); del Xg; torch.cuda.empty_cache(); return net, best

def apply(det, sub_net, call_net, fl):
    U = []
    for f in fl:
        u = decode_units(predict_file(det, f))
        if len(u): u["sound.files"] = f; U.append(u)
    u = pd.concat(U, ignore_index=True)
    Iu, Tu = file_windows(u, **SUB_KW); pc = cnn_predict(sub_net, Iu, Tu)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pdt = pdt / pdt.sum(1, keepdims=True)
    for j, c in enumerate(CLASSES): u[f"cnn_p_{c}"] = pc[:, j]; u[f"detn_p_{c}"] = pdt[:, j]
    c = u.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), n_sub=("start", "size")).reset_index()
    Ik, Tk = file_windows(c, **CALL_KW); pk = cnn_predict(call_net, Ik, Tk)
    for j, l in enumerate(LAB): c[f"call_p_{l}"] = pk[:, j]
    return u, c

ysub = man["subtype.label"].map({c: i for i, c in enumerate(CLASSES)}).values
ycall = calls_m.subtype.map({l: i for i, l in enumerate(LAB)}).values
for k, (tri, hoi) in enumerate(folds):
    out = os.path.join(V3, f"oof_fold{k}.pkl")
    if os.path.exists(out): continue
    t0 = time.time(); trf, hof = tr_split.flac[tri].tolist(), tr_split.flac[hoi].tolist()
    print(f"fold {k}: train {len(trf)} recordings, held-out {len(hof)}", flush=True)
    dp = os.path.join(V3, f"fold{k}_det.pt")
    if os.path.exists(dp): det = Net().to(dev); det.load_state_dict(torch.load(dp))
    else: det = train_detector(trf, 10 + k); torch.save(det.state_dict(), dp)
    print(f"  detector ({(time.time() - t0) / 60:.1f} min)", flush=True)
    s_tr = np.where(man["sound.files"].isin(trf))[0]; s_va = np.where(man["sound.files"].isin(files["val"]))[0]
    sub_net, sb = train_cnn(Im, Tm, ysub, s_tr, s_va, 3, 15, 128, 3, False, 20 + k)
    c_tr = np.where(calls_m["sound.files"].isin(trf))[0]; c_va = np.where(calls_m["sound.files"].isin(files["val"]))[0]
    call_net, cb = train_cnn(Ic, Tc, ycall, c_tr, c_va, len(LAB), 20, 64, 4, True, 30 + k)
    print(f"  CNNs val {sb:.3f} {cb:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = {"heldout": apply(det, sub_net, call_net, hof), "val": apply(det, sub_net, call_net, files["val"]),
           "test": apply(det, sub_net, call_net, files["test"]), "heldout_files": hof}
    pickle.dump(res, open(out, "wb"))
    for nm, mdl in [("det", det), ("sub", sub_net), ("call", call_net)]: torch.save(mdl.state_dict(), os.path.join(V3, f"fold{k}_{nm}.pt"))
    print(f"fold {k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    del det, sub_net, call_net; torch.cuda.empty_cache()
print("all folds done")
