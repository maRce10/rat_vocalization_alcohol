"""v12: can SqueakID's decision settings be tuned for COUNTS per recording and subtype (what the analyses use), with no retraining?
Settings: detection thresholds THR_A (call activity) and THR_O (piece onsets), weight of the call CNN vs the sequence rule (W, now 0.7)
and one additive bias per subtype on the fused score (corrects subtypes that are systematically over- or under-counted).
Data: the 3 session folds of the TRAINING recordings (annotated only); each recording is processed by the fold models (detector,
piece CNN, call CNN) that never saw its session, with the SqueakID 0.8.0 engine; the sequence rule is learned from the other folds.
Nested: settings are chosen on 2 folds and scored on the third. The test recordings are not read.
Usage: python v12_tune_counts.py -> output/v12_counts/*.csv"""
import os, sys, pickle, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/Dropbox/software/SqueakID/usvtools/inst/python")); import usvdetect as U
from sklearn.model_selection import GroupKFold
P = "/home/m/Dropbox/Projects/rat_vocalization_alcohol"; A = "/home/m/perch_work/usv_data/c3188/"; V3 = os.path.expanduser("~/perch_work/v3")
O = f"{P}/output/v12_counts"; W12 = os.path.expanduser("~/perch_work/v12"); os.makedirs(O, exist_ok=True); os.makedirs(W12, exist_ok=True)
split = pd.read_csv(f"{P}/data/processed/detection_split.csv"); split = split[split.n > 0].reset_index(drop=True)
tr = split[split.set == "train"].reset_index(drop=True); folds = list(GroupKFold(3).split(tr, groups=tr.session))   # same folds as v3_oof.py
fold_of = {f: k for k, (_, h) in enumerate(folds) for f in tr.flac[h]}; FILES = sorted(fold_of)
su = pd.read_csv(f"{P}/data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv", usecols=["sound.files", "start", "end", "call_id", "subtype.label"])
lab = pd.read_csv(f"{P}/data/processed/call_level_features.csv", usecols=["call_id", "subtype"])
su = su[su["sound.files"].isin(FILES)].merge(lab, on="call_id"); g = su.sort_values("start").groupby("call_id")
G = pd.DataFrame({"file": g["sound.files"].first(), "subtype": g.subtype.first().str.replace("[- ]", ".", regex=True), "seq": g["subtype.label"].agg("-".join)}).reset_index(drop=True)
LAB = list(U.LAB); K = len(LAB); G["fold"] = G.file.map(fold_of)
TRUE = G.groupby(["file", "subtype"]).size().unstack(fill_value=0).reindex(index=FILES, columns=LAB, fill_value=0).values
GRID = list(itertools.product([0.4, 0.5, 0.6, 0.7], [0.4, 0.5, 0.6, 0.7]))
print(len(FILES), "training recordings,", len(G), "calls,", tr.session.nunique(), "sessions", flush=True)

# ---------- 1. out-of-fold calls for every threshold pair (GPU, cached)
cache = f"{W12}/oof_calls.pkl"
if not os.path.exists(cache):
    out = {}; t0 = time.time()
    for k in range(3):
        d = f"{W12}/fold{k}"; os.makedirs(d, exist_ok=True)
        for p in ("det", "sub", "call"):
            if not os.path.exists(f"{d}/fold{k}_{p}.pt"): os.symlink(f"{V3}/fold{k}_{p}.pt", f"{d}/fold{k}_{p}.pt")
        det = U.Detector(d, device="cuda")
        lk = G[G.fold != k].groupby("seq")["subtype"].agg(lambda s: s.value_counts().index[0]).to_dict()     # rule from the other folds
        rule = lambda s: lk.get(s, U.fallback(s))
        for f in [f for f in FILES if fold_of[f] == k]:
            x = U._read(A + f); sp = det.spectrogram(x); sp[det.out_rows] = 0; p = det.frame_probs(sp)
            for ta, to in GRID:
                U.THR_A, U.THR_O = ta, to; u = det.decode_units(p)
                if not len(u): out[(f, ta, to)] = None; continue
                Iu, Tu = det.windows(x, u.start.values, u.end.values, min_win=0.100, nt=196, pad=0.010); pc = det.cnn_probs(det.subs, Iu, Tu)
                pdt = u[[f"det_p_{c}" for c in U.CLASSES]].values; pa = (pdt / pdt.sum(1, keepdims=True) + pc) / 2; u["t"] = np.array(U.CLASSES)[pa.argmax(1)]
                c = u.groupby("call").agg(start=("call_start", "first"), end=("call_end", "first"), seq=("t", "-".join)).reset_index()
                R = np.stack([(c.seq.map(rule) == l).values for l in LAB], 1).astype(np.float32)
                Ik, Tk = det.windows(x, c.start.values, c.end.values, min_win=0.200, nt=256, pad=0.020); pk = det.cnn_probs(det.calls, Ik, Tk).astype(np.float32)
                out[(f, ta, to)] = (c[["start", "end"]].values, pk, R)
            print(f"fold {k} {f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        del det
    U.THR_A, U.THR_O = 0.6, 0.6; pickle.dump(out, open(cache, "wb"), protocol=4)
OUT = pickle.load(open(cache, "rb"))

# ---------- 2. counts for a setting; tuning on some folds, scoring on others (CPU)
def counts(files, ta, to, w, b):
    M = np.zeros((len(files), K))
    for i, f in enumerate(files):
        r = OUT[(f, ta, to)]
        if r is None: continue
        s = np.log(w * r[1] + (1 - w) * r[2] + 1e-4) + b; M[i] = np.bincount(s.argmax(1), minlength=K)
    return M
idx = {f: i for i, f in enumerate(FILES)}
def err(files, M): T = TRUE[[idx[f] for f in files]]; return np.abs(M - T).sum()            # summed |pred - true| over recording x subtype
def overlap(files, M):
    T = TRUE[[idx[f] for f in files]]; o = [np.minimum(t / t.sum(), m / max(m.sum(), 1)).sum() for t, m in zip(T, M) if t.sum() > 0]; return np.mean(o)
DEF = (0.6, 0.6, 0.7, np.zeros(K))
def fit(files):
    best = None
    for ta, to in GRID:
        for w in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            e = err(files, counts(files, ta, to, w, np.zeros(K)))
            if best is None or e < best[0]: best = (e, ta, to, w)
    _, ta, to, w = best; b = np.zeros(K)
    for _ in range(3):                                                    # coordinate descent on the subtype biases
        for j in range(K):
            cand = [(err(files, counts(files, ta, to, w, np.r_[b[:j], v, b[j + 1:]])), v) for v in np.round(np.arange(-1.5, 1.51, 0.1), 2)]
            b[j] = min(cand)[1]
    return ta, to, w, b
res, chosen, PRED_D, PRED_T = [], [], {}, {}
for k in range(3):
    trf = [f for f in FILES if fold_of[f] != k]; tef = [f for f in FILES if fold_of[f] == k]
    ta, to, w, b = fit(trf); chosen.append(dict(fold=k, THR_A=ta, THR_O=to, W=w, **{f"bias_{l}": round(v, 2) for l, v in zip(LAB, b)}))
    Md, Mt = counts(tef, *DEF), counts(tef, ta, to, w, b); PRED_D.update(zip(tef, Md)); PRED_T.update(zip(tef, Mt))
    res.append(dict(fold=k, recordings=len(tef), error_default=err(tef, Md), error_tuned=err(tef, Mt), overlap_default=overlap(tef, Md), overlap_tuned=overlap(tef, Mt)))
    print(chosen[-1], res[-1], flush=True)
C = pd.DataFrame(chosen); R_ = pd.DataFrame(res); C.to_csv(f"{O}/settings_per_fold.csv", index=False); R_.round(4).to_csv(f"{O}/nested_cv.csv", index=False)
Md = np.array([PRED_D[f] for f in FILES]); Mt = np.array([PRED_T[f] for f in FILES])
tot = dict(error_default=err(FILES, Md), error_tuned=err(FILES, Mt), overlap_default=overlap(FILES, Md), overlap_tuned=overlap(FILES, Mt),
           true_calls=int(TRUE.sum()), pred_default=int(Md.sum()), pred_tuned=int(Mt.sum())); print(tot, flush=True)
st = pd.DataFrame({"subtype": LAB, "true": TRUE.sum(0), "default": Md.sum(0), "tuned": Mt.sum(0)}); print(st.to_string(index=False)); st.to_csv(f"{O}/totals_per_subtype.csv", index=False)
ses = tr.set_index("flac").session; us = tr.session.unique(); rng = np.random.default_rng(12); B = []
for _ in range(2000):                                                     # bootstrap over sessions of the nested-CV predictions
    s = rng.choice(us, len(us)); fl = [f for x in s for f in FILES if ses[f] == x]; ii = [idx[f] for f in fl]
    B.append(dict(error_change_pct=100 * (err(fl, Mt[ii]) / err(fl, Md[ii]) - 1), overlap_change=100 * (overlap(fl, Mt[ii]) - overlap(fl, Md[ii]))))
B = pd.DataFrame(B); ci = pd.DataFrame({"mean": B.mean(), "low": B.quantile(0.025), "high": B.quantile(0.975)}); print(ci.round(2).to_string(), flush=True)
pd.concat([pd.DataFrame([tot]).T.rename(columns={0: "value"}), ci.stack().rename("value").to_frame()]).to_csv(f"{O}/summary.csv")
final = fit(FILES); pd.DataFrame([dict(THR_A=final[0], THR_O=final[1], W=final[2], **{f"bias_{l}": round(v, 2) for l, v in zip(LAB, final[3])})]).to_csv(f"{O}/settings_all_training.csv", index=False)
print("settings from all training folds:", final, flush=True)
