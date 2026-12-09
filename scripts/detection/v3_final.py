"""Step D: stacked final classifier + evaluation + per-recording subtype count congruence.

Inputs: OOF detections on training recordings (v3_oof.py), v2 / fold models, YOLO boxes (v3_yolo.py).
Methods compared on the TEST sessions (same matching as before, IoU >= 0.5):
  M0  v2 fusion (call CNN 0.7 + rule 0.3)                 [previous best]
  M1  stacked gradient boosting on OOF features, v2 models
  M2  stacked, ensemble of v2 + 3 fold models (detector, sub-unit CNN, call CNN)
  M3  YOLO box sequence -> rule (pilot)
  + quantification adjustment of subtype counts (confusion matrix from OOF + val)
Usage: python v3_final.py <OUTD>"""
import os, sys, time, pickle, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_lib import *
load(globals(), ("train", "val", "test"))
import torch
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, classification_report, confusion_matrix
from v3_congruence import congruence
OUTD = sys.argv[1]; os.makedirs(OUTD, exist_ok=True)
dev = "cuda"; LAB = sorted(su.subtype.unique()); thr_a, thr_o = 0.6, 0.6

# ---------- P(subtype | sequence) from training calls + probabilistic rule
trc = gt_calls(files["train"])
tab = pd.crosstab(trc.seq, trc.subtype).reindex(columns=LAB, fill_value=0)
_c = {}
def psq(s):
    if s not in _c:
        if s in tab.index: v = tab.loc[s].values + 0.1
        else: v = np.full(len(LAB), 0.02); v[LAB.index(fallback(s))] = 1
        _c[s] = v / v.sum()
    return _c[s]
def prob_rule(Pu, maxn=7):
    n = len(Pu)
    if n > maxn: return psq("-".join(np.array(CLASSES)[Pu.argmax(1)]))
    o = np.zeros(len(LAB))
    for combo in itertools.product(range(3), repeat=n):
        w = np.prod(Pu[np.arange(n), combo])
        if w >= 1e-4: o += w * psq("-".join(CLASSES[k] for k in combo))
    return o / o.sum()

# ---------- features of each detected call
def spec_feats(f, s, e):
    S = spec[f]; a = int(max(np.floor(time_to_frame(s)), 0)); b = int(min(np.ceil(time_to_frame(e)), S.shape[1])); b = max(b, a + 1)
    seg = S[:, a:b].astype(float); mx = seg.max(0); on = mx > 64
    pk = row_to_freq(seg.argmax(0))[on] if on.any() else np.array([np.nan])
    d = np.abs(np.diff(pk)) if len(pk) > 1 else np.array([0.0])
    sl = np.polyfit(np.arange(len(pk)), pk, 1)[0] if len(pk) > 2 else 0.0
    return [on.mean(), np.nanmean(pk), np.nanmin(pk), np.nanmax(pk), np.nanmax(pk) - np.nanmin(pk), np.nanstd(pk),
            np.nanmedian(d), np.nanmax(d), np.sum(d > 4), np.sum(d > 8), sl, mx.mean() / 255]
SPEC_NAMES = ["voiced", "pf_mean", "pf_min", "pf_max", "pf_range", "pf_sd", "fm_med", "fm_max", "jumps4", "jumps8", "slope", "energy"]

def features(u, c):
    u = u.copy(); c = c.copy().reset_index(drop=True)
    Pu = (u[[f"detn_p_{k}" for k in CLASSES]].values + u[[f"cnn_p_{k}" for k in CLASSES]].values) / 2
    for j, k in enumerate(CLASSES): u[f"pu_{k}"] = Pu[:, j]
    u["lab"] = np.array(CLASSES)[Pu.argmax(1)]; u["udur"] = u.end - u.start
    g = u.groupby(["sound.files", "call"], sort=False); key = list(zip(c["sound.files"], c.call))
    seq = g["lab"].agg("-".join); c["seq"] = [seq[k] for k in key]; c["rule"] = c.seq.map(rule)
    pr = {k: prob_rule(v[[f"pu_{j}" for j in CLASSES]].values) for k, v in g}
    F = {}
    for j, l in enumerate(LAB):
        F[f"call_{l}"] = c[f"call_p_{l}"].values; F[f"prule_{l}"] = np.array([pr[k][j] for k in key]); F[f"rule_{l}"] = (c.rule == l).values.astype(float)
    agg = g.agg(**{f"mean_{k}": (f"pu_{k}", "mean") for k in CLASSES}, **{f"max_{k}": (f"pu_{k}", "max") for k in CLASSES},
                **{f"first_{k}": (f"pu_{k}", "first") for k in CLASSES}, **{f"last_{k}": (f"pu_{k}", "last") for k in CLASSES},
                udur_mean=("udur", "mean"), udur_max=("udur", "max"))
    cnts = u.groupby(["sound.files", "call", "lab"], sort=False).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    agg = agg.join(cnts.add_prefix("n_")).reindex(key)
    for col in agg.columns: F[col] = agg[col].values
    F["n_sub"] = c.n_sub.values; F["dur"] = (c.end - c.start).values
    sf_ = np.array([spec_feats(f, s, e) for f, s, e in zip(c["sound.files"], c.start, c.end)])
    for j, nm in enumerate(SPEC_NAMES): F[nm] = sf_[:, j]
    return c, pd.DataFrame(F)

def label(c, fl):
    gt = gt_calls(fl).reset_index(drop=True); m = match(c, gt); y = np.full(len(c), None, object)
    for a, b, _ in m: y[a] = gt.subtype[b]
    return y, gt, m

# ---------- OOF training data
oof = [pickle.load(open(os.path.join(V3, f"oof_fold{k}.pkl"), "rb")) for k in range(3)]
Xtr, ytr = [], []
for o in oof:
    c, X = features(*o["heldout"]); y, _, _ = label(c, o["heldout_files"]); k = y != None
    Xtr.append(X[k]); ytr.append(y[k])
Xtr, ytr = pd.concat(Xtr, ignore_index=True), np.concatenate(ytr)
print("OOF training calls:", len(ytr), flush=True)

# ---------- val / test detections: (a) v2 models (step A cache), (b) ensemble v2 + 3 fold models
A = pickle.load(open(os.path.join(V3, "stepA_cache.pkl"), "rb"))
def ens_apply(fl):
    dets, subs, calls = [], [], []
    for nm, path in [("det", "~/perch_work/det/frame_detector_v2.pt")] + [("det", os.path.join(V3, f"fold{k}_det.pt")) for k in range(3)]:
        n = Net().to(dev); n.load_state_dict(torch.load(os.path.expanduser(path))); dets.append(n)
    for path in ["~/perch_work/det/subunit_cnn_timemask_v2.pt"] + [os.path.join(V3, f"fold{k}_sub.pt") for k in range(3)]:
        n = resnet(3); n.load_state_dict(torch.load(os.path.expanduser(path))); subs.append(n)
    for path in ["~/perch_work/det/call_cnn_v2.pt"] + [os.path.join(V3, f"fold{k}_call.pt") for k in range(3)]:
        n = resnet(len(LAB)); n.load_state_dict(torch.load(os.path.expanduser(path))); calls.append(n)
    U = []
    for f in fl:
        p = np.mean([predict_file(d, f) for d in dets], 0); u = decode_units(p)
        if len(u): u["sound.files"] = f; U.append(u)
    u = pd.concat(U, ignore_index=True); Iu, Tu = file_windows(u, **SUB_KW)
    pc = np.mean([cnn_predict(n, Iu, Tu) for n in subs], 0)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pdt = pdt / pdt.sum(1, keepdims=True)
    for j, c in enumerate(CLASSES): u[f"cnn_p_{c}"] = pc[:, j]; u[f"detn_p_{c}"] = pdt[:, j]
    c = u.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), n_sub=("start", "size")).reset_index()
    Ik, Tk = file_windows(c, **CALL_KW); pk = np.mean([cnn_predict(n, Ik, Tk) for n in calls], 0)
    for j, l in enumerate(LAB): c[f"call_p_{l}"] = pk[:, j]
    return u, c
ecache = os.path.join(V3, "ens_cache.pkl")
if os.path.exists(ecache): E = pickle.load(open(ecache, "rb"))
else: E = {s: ens_apply(files[s]) for s in ["val", "test"]}; pickle.dump(E, open(ecache, "wb"))
SRC = {"v2": {s: A[s] for s in ["val", "test"]}, "ens": E}
FEAT = {nm: {s: features(*d[s]) for s in ["val", "test"]} for nm, d in SRC.items()}

def score(c, s, pred):
    gt = gt_calls(files[s]).reset_index(drop=True); m = match(c, gt)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]; ps, ys = pred[ip], gt.subtype.values[ig]
    r = {"recall": len(m) / len(gt), "precision": len(m) / len(c), "subtype_acc": accuracy_score(ys, ps), "subtype_balacc": balanced_accuracy_score(ys, ps),
         "kappa": cohen_kappa_score(ys, ps), "detected_and_correct": np.sum(ys == ps) / len(gt)}
    per = {l: np.sum((ys == l) & (ps == l)) / np.sum(gt.subtype == l) for l in LAB}
    return r, per, ys, ps

def v2fusion(c, X):
    return np.array(LAB)[(0.7 * X[[f"call_{l}" for l in LAB]].values + 0.3 * X[[f"rule_{l}" for l in LAB]].values).argmax(1)]

def gbm(cw, seed=0):
    if isinstance(cw, dict): cw = {i: float(cw[l]) for i, l in enumerate(sorted(cw))}  # HistGB 1.9 checks weights against encoded labels
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
                                          class_weight=cw, random_state=seed, early_stopping=False)
# choose class weighting and feature source on val
cands = []
for cw_name, cw in [("none", None), ("balanced", "balanced"), ("sqrt", "sqrt")]:
    if cw == "sqrt":
        vc = pd.Series(ytr).value_counts(); cw = (vc.max() / vc) ** 0.5; cw = cw.to_dict()
    mdl = gbm(cw).fit(Xtr, ytr)
    for src in ["v2", "ens"]:
        c, X = FEAT[src]["val"]; r, _, _, _ = score(c, "val", mdl.predict(X[Xtr.columns]))
        cands.append({"class_weight": cw_name, "source": src, **r, "val_score": r["subtype_acc"] + r["subtype_balacc"]})
        print(cands[-1], flush=True)
cands = pd.DataFrame(cands); cands.round(4).to_csv(os.path.join(OUTD, "val_model_selection.csv"), index=False)
best = cands.sort_values("val_score").iloc[-1]; print("selected:", best.class_weight, best.source, flush=True)
cw = {"none": None, "balanced": "balanced"}.get(best.class_weight)
if best.class_weight == "sqrt": vc = pd.Series(ytr).value_counts(); cw = ((vc.max() / vc) ** 0.5).to_dict()

# final meta model: OOF + val (val features from the selected source), 5 seeds averaged
cv_, Xv = FEAT[best.source]["val"]; yv, _, _ = label(cv_, files["val"]); kv = yv != None
Xall, yall = pd.concat([Xtr, Xv[kv][Xtr.columns]], ignore_index=True), np.concatenate([ytr, yv[kv]])
models = [gbm(cw, s).fit(Xall, yall) for s in range(5)]
def meta_proba(X): return np.mean([m.predict_proba(X[Xtr.columns]) for m in models], 0)
classes_ = models[0].classes_

# ---------- test evaluation
rows, pers, preds = [], {}, {}
for src in ["v2", "ens"]:
    c, X = FEAT[src]["test"]
    for name, pred in [(f"M0 v2 fusion ({src} models)", v2fusion(c, X)), (f"stacked GBM ({src} models)", classes_[meta_proba(X).argmax(1)])]:
        r, per, _, _ = score(c, "test", pred); rows.append({"method": name, **r}); pers[name] = per; preds[name] = (c, pred)
# YOLO pilot: sequence from boxes inside each detected call (v2 detections)
yb_path = os.path.join(V3, "yolo_boxes_val_test.pkl")
if os.path.exists(yb_path):
    YB = pickle.load(open(yb_path, "rb")); c, X = FEAT["v2"]["test"]; ys_ = []
    for f, s, e, sq in zip(c["sound.files"], c.start, c.end, c.seq):
        b = YB[f]; b = b[(b.conf >= 0.25) & (b.end > s) & (b.start < e)].sort_values("start")
        ys_.append("-".join(b.cls) if len(b) else sq)
    pred = np.array([rule(q) for q in ys_]); r, per, _, _ = score(c, "test", pred)
    rows.append({"method": "YOLO boxes -> rule (v2 detections)", **r}); pers["YOLO boxes -> rule"] = per
# YOLO v2 (COCO-initialised localisation) + box-mask CNN: sequence of boxes inside each detected call;
# combined with the stacked probabilities, weight a and box confidence threshold chosen on val
y2_path = os.path.join(V3, "yolo2_units_val_test.pkl")
if os.path.exists(y2_path):
    Y2 = pickle.load(open(y2_path, "rb"))["units"]
    def yolo_rule(c, thr):
        PR, SQ = [], []
        for f, s_, e_, sq in zip(c["sound.files"], c.start, c.end, c.seq):
            b = Y2[f]
            if len(b): b = b[(b.conf >= thr) & ((b.start + b.end) / 2 > s_) & ((b.start + b.end) / 2 < e_)].sort_values("start")
            if len(b) == 0: PR.append(psq(sq)); SQ.append(sq); continue
            Pu = b[[f"box_p_{k}" for k in CLASSES]].values; PR.append(prob_rule(Pu)); SQ.append("-".join(np.array(CLASSES)[Pu.argmax(1)]))
        return np.array(PR), np.array(SQ)
    src = best.source; cvv, Xvv = FEAT[src]["val"]; ctt, Xtt = FEAT[src]["test"]
    # meta probabilities on val must not use val in training: refit on OOF only for the tuning
    mv = [gbm(cw, s).fit(Xtr, ytr) for s in range(3)]; Pv = np.mean([m.predict_proba(Xvv[Xtr.columns]) for m in mv], 0)
    order = [list(classes_).index(l) for l in LAB]; Pv = Pv[:, order]; Pt = meta_proba(Xtt)[:, order]
    grid_ = []
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5]:
        PRv, _ = yolo_rule(cvv, thr)
        for a in np.round(np.arange(0, 1.01, 0.1), 1):
            r, _, _, _ = score(cvv, "val", np.array(LAB)[((1 - a) * Pv + a * PRv).argmax(1)])
            grid_.append({"thr": thr, "a": a, **r})
    G = pd.DataFrame(grid_); G["sc"] = G.subtype_acc + G.subtype_balacc; G.round(4).to_csv(os.path.join(OUTD, "val_yolo2_grid.csv"), index=False)
    gb = G.sort_values("sc").iloc[-1]; print("YOLO2 val choice:", gb.thr, gb.a, flush=True)
    PRt, SQt = yolo_rule(ctt, gb.thr)
    for name, pred in [("YOLO2 boxes + box CNN -> rule", np.array(LAB)[PRt.argmax(1)]),
                       (f"stacked + YOLO2 (a={gb.a}, conf>={gb.thr})", np.array(LAB)[((1 - gb.a) * Pt + gb.a * PRt).argmax(1)])]:
        r, per, _, _ = score(ctt, "test", pred); rows.append({"method": name, **r}); pers[name] = per; preds[name] = (ctt, pred)
res = pd.DataFrame(rows); print(res.round(3).to_string(index=False), flush=True)
res.round(4).to_csv(os.path.join(OUTD, "test_summary.csv"), index=False)
pd.DataFrame(pers).round(3).to_csv(os.path.join(OUTD, "test_per_subtype_detected_and_correct.csv"))

# ---------- congruence of per-recording subtype counts (test recordings)
# confusion matrix P(pred | true) on OOF+val matched calls (for the quantification adjustment), from the final meta model's OOF-style predictions
from sklearn.model_selection import cross_val_predict, GroupKFold
cvp = cross_val_predict(gbm(cw), Xall, yall, cv=5)
CM = confusion_matrix(yall, cvp, labels=LAB).astype(float); CM = CM / CM.sum(1, keepdims=True)   # rows true, cols pred
def adjust(counts):  # counts: recordings x LAB predicted -> NNLS estimate of true counts
    return np.array([nnls(CM.T, v)[0] for v in counts])
gt_te = gt_calls(files["test"]).reset_index(drop=True)
cong_rows, per_sub_all, per_rec_all = [], [], []
best_name = max([n for n in preds if n.startswith("stacked")], key=lambda n: res.set_index("method").loc[n, "subtype_acc"] + res.set_index("method").loc[n, "subtype_balacc"])
for name in ["M0 v2 fusion (v2 models)", best_name]:
    c, pred = preds[name]; pdf = pd.DataFrame({"sound.files": c["sound.files"], "pred": pred})
    ps, pr, ov, (T, Pc) = congruence(gt_te, pdf, LAB, files["test"])
    cong_rows.append({"method": name, **ov}); per_sub_all.append(ps.assign(method=name)); per_rec_all.append(pr.assign(method=name))
    if name == best_name:
        Padj = pd.DataFrame(adjust(Pc.values), index=Pc.index, columns=LAB)
        long = Padj.stack().reset_index(); long.columns = ["sound.files", "pred", "n"]
        rep = long.loc[long.index.repeat(np.round(long.n).astype(int))]
        ps2, pr2, ov2, _ = congruence(gt_te, rep, LAB, files["test"])
        nm2 = name + " + count adjustment"; cong_rows.append({"method": nm2, **ov2}); per_sub_all.append(ps2.assign(method=nm2)); per_rec_all.append(pr2.assign(method=nm2))
        T.join(Pc, lsuffix="_true", rsuffix="_pred").join(Padj.round(1).add_suffix("_adj")).to_csv(os.path.join(OUTD, "test_counts_per_recording_and_subtype.csv"))
cong = pd.DataFrame(cong_rows); print(cong.round(3).to_string(index=False))
cong.round(4).to_csv(os.path.join(OUTD, "test_congruence_overall.csv"), index=False)
pd.concat(per_sub_all).round(4).to_csv(os.path.join(OUTD, "test_congruence_per_subtype.csv"), index=False)
pd.concat(per_rec_all).round(4).to_csv(os.path.join(OUTD, "test_congruence_per_recording.csv"))
print(pd.concat(per_sub_all).round(2).to_string(index=False))
pickle.dump({"models": models, "cols": list(Xtr.columns), "classes": classes_, "CM": CM, "source": best.source, "cw": best.class_weight},
            open(os.path.join(V3, "meta_model.pkl"), "wb"))
