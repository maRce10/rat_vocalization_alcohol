"""v14, step 2: can the false-positive filter of the 50-kHz counter (logistic regression on 24 measurements of each detection,
v5_verifier.py; today applied only to recordings WITHOUT bedding) be used on every recording, so the program needs no bedding
option? Uses the out-of-fold predictions of v14_counter.py (training recordings only; 3 folds) for each counter version.
Detections: installed activity / onset thresholds, no confidence filter. Each fold is scored with filters fitted on the other two:
  confidence      mean activity probability >= c (c chosen on the other folds)
  as now          filter on recordings without bedding, confidence on recordings with bedding
  filter for all  the same filter on every recording (bedding plays no part)
The filter's probability threshold is chosen by grouped cross-validation inside the other two folds.
Output: output/v14_counter/verifier_{TYPE}_summary.csv, verifier_{TYPE}_per_recording.csv, verifier_{TYPE}_bootstrap.csv
Usage: TYPE=50 python v14_verifier.py base mix filtmix ..."""
import os, sys, pickle
V14 = sys.argv[1:]; sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v14_counter import *
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
TA, TO = (0.4, 1.01) if TYPE == "50" else (0.3, 0.9)
RF_KHZ = rf; INB = (RF_KHZ >= 25) if TYPE == "50" else ((RF_KHZ >= 15) & (RF_KHZ <= 35)); OFFB = ~INB if TYPE == "50" else (RF_KHZ > 40)
FEATS = ["dur_ms", "p_mean", "p_max", "p_min", "p_std", "on_max", "off_max", "amp_mean", "amp_max", "amp_std", "pf_mean", "pf_std", "pf_range",
         "pf_slope", "pf_jump", "ctx_amp", "snr", "ctx_p", "entropy", "bw_khz", "offband", "n_2s", "gap_prev", "gap_next"]
BED = dict(zip(rec["sound.files"], rec.bedding)); UNIT = dict(zip(rec["sound.files"], rec.unit)); GRP = dict(zip(rec["sound.files"], rec.group))

def features(f, p, c):                                                  # = v5_verifier.py / SqueakID, without the bedding flag
    S = spec[f]; T = S.shape[1]; rows = []; p = p.astype(np.float32)
    a_ = np.clip(np.round(time_to_frame(c.start.values)).astype(int), 0, T - 1); b_ = np.clip(np.round(time_to_frame(c.end.values)).astype(int), a_ + 1, T)
    st = c.start.values; rfb = RF_KHZ[INB]
    for i, (a, b) in enumerate(zip(a_, b_)):
        X = S[:, a:b].astype(np.float32); Xb = X[INB]; fm = Xb.max(0); pk = rfb[Xb.argmax(0)]; pr = p[0, a:b]
        ctx = np.r_[np.arange(max(a - 150, 0), max(a - 20, 0)), np.arange(min(b + 20, T), min(b + 150, T))]
        ctx_amp = np.median(S[INB][:, ctx].max(0)) if len(ctx) else fm.mean()
        ms = Xb.mean(1); q = ms - ms.min() + 1e-6; q /= q.sum()
        rows.append([(b - a) * HOP_S * 1000, pr.mean(), pr.max(), pr.min(), pr.std(), p[1, max(a - 3, 0):a + 4].max(), p[2, max(b - 4, 0):b + 3].max(),
                     fm.mean() / 255, fm.max() / 255, fm.std() / 255, pk.mean(), pk.std(), pk.max() - pk.min(),
                     np.polyfit(np.arange(len(pk)), pk, 1)[0] if len(pk) > 1 else 0.0, np.median(np.abs(np.diff(pk))) if len(pk) > 1 else 0.0,
                     ctx_amp / 255, (fm.mean() - ctx_amp) / 255, p[0, ctx].mean() if len(ctx) else 0.0, -(q * np.log(q)).sum() / np.log(len(q)),
                     (ms > ms.max() - 15).sum() * np.abs(np.diff(rfb)).mean(), (X[OFFB].max(0).mean() - fm.mean()) / 255,
                     ((st > st[i] - 2) & (st < st[i] + 2)).sum() - 1, min(st[i] - st[i - 1], 10) if i > 0 else 10.0, min(st[i + 1] - st[i], 10) if i < len(st) - 1 else 10.0])
    return pd.DataFrame(rows, columns=FEATS)

def matched(d, g):
    tp = np.zeros(len(d), bool)
    if not len(d) or not len(g): return tp
    it = np.clip(np.minimum(d.end.values[:, None], g.end.values) - np.maximum(d.start.values[:, None], g.start.values), 0, None)
    iou = it / (np.maximum(d.end.values[:, None], g.end.values) - np.minimum(d.start.values[:, None], g.start.values)); a, b = set(), set()
    for j in np.argsort(-iou, axis=None):
        i1, i2 = np.unravel_index(j, iou.shape)
        if iou[i1, i2] < 0.5: break
        if i1 in a or i2 in b: continue
        a.add(i1); b.add(i2); tp[i1] = True
    return tp

NTRUE = {f: len(GT.get(f, [])) for f in FILES}
def f1_keep(C, keep, fl):
    n = sum(NTRUE[f] for f in fl); return 2 * (C.tp.values & keep).sum() / max(n + keep.sum(), 1)
def best_thr(C, score, fl, grid): return max(grid, key=lambda t: f1_keep(C, score >= t, fl))
def logit(): return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

rows_all = []
for v in V14:
    cp = f"{W14}/cands_{TYPE}_{v}.pkl"
    if os.path.exists(cp): C = pickle.load(open(cp, "rb"))
    else:
        PR = pickle.load(open(f"{W14}/oof_{TYPE}_{v}.pkl", "rb")); out = []
        for f in FILES:
            c = decode(PR[f], TA, TO)
            if not len(c): continue
            c = pd.concat([c, features(f, PR[f], c)], axis=1); c["file"] = f; c["tp"] = matched(c, GT.get(f, pd.DataFrame(columns=["start", "end"]))); out.append(c)
        C = pd.concat(out, ignore_index=True); pickle.dump(C, open(cp, "wb"))
    C = C.loc[:, ~C.columns.duplicated()]                                # p_mean comes from decode() and from features()
    C["fold"] = C.file.map(FOLD); C["unit"] = C.file.map(UNIT); C["bed"] = C.file.map(BED); keep = {m: np.zeros(len(C), bool) for m in ("confidence", "as now", "filter for all")}
    for k in range(3):
        tr, te = (C.fold != k).values, (C.fold == k).values; ftr = [f for f in FILES if FOLD[f] != k]; Ct = C[tr].reset_index(drop=True)
        cg = np.round(np.arange(0, 0.91, 0.05), 2); c_ = best_thr(Ct, Ct.p_mean.values, ftr, cg)                      # confidence
        cv = np.zeros(len(Ct))                                                                                         # filter: inner CV for its threshold
        for a, b in GroupKFold(3).split(Ct, groups=Ct.unit): cv[b] = logit().fit(Ct[FEATS].values[a], Ct.tp.values[a]).predict_proba(Ct[FEATS].values[b])[:, 1]
        t_ = best_thr(Ct, cv, ftr, np.round(np.arange(0.1, 0.91, 0.025), 3)); m = logit().fit(Ct[FEATS].values, Ct.tp.values)
        nb = ~Ct.bed.values.astype(bool); cvn = np.zeros(nb.sum())                                                     # as now: filter trained / tuned without bedding
        Cn = Ct[nb].reset_index(drop=True); fn = [f for f in ftr if not BED[f]]
        for a, b in GroupKFold(min(3, Cn.unit.nunique())).split(Cn, groups=Cn.unit): cvn[b] = logit().fit(Cn[FEATS].values[a], Cn.tp.values[a]).predict_proba(Cn[FEATS].values[b])[:, 1]
        tn = best_thr(Cn, cvn, fn, np.round(np.arange(0.1, 0.91, 0.025), 3)); mn = logit().fit(Cn[FEATS].values, Cn.tp.values)
        Ce = C[te]; pe = m.predict_proba(Ce[FEATS].values)[:, 1]; pn = mn.predict_proba(Ce[FEATS].values)[:, 1]
        keep["confidence"][te] = Ce.p_mean.values >= c_; keep["filter for all"][te] = pe >= t_
        keep["as now"][te] = np.where(Ce.bed.values.astype(bool), Ce.p_mean.values >= c_, pn >= tn)
        print(f"{v} fold {k}: confidence {c_}, filter for all {t_}, filter without bedding {tn}", flush=True)
    for meth, kp in keep.items():
        for f in FILES:
            s = (C.file == f).values; rows_all.append({"version": v, "method": meth, "file": f, "group": GRP[f], "unit": UNIT[f], "true": NTRUE[f], "pred": int(kp[s].sum()), "tp": int((kp & C.tp.values)[s].sum())})
R = pd.DataFrame(rows_all); R.to_csv(f"{OUT}/verifier_{TYPE}_per_recording.csv", index=False)
S = []
for (v, m, g), d in pd.concat([R.assign(group="All"), R]).groupby(["version", "method", "group"]):
    S.append({"version": v, "method": m, "group": g, "recall": d.tp.sum() / d.true.sum(), "precision": d.tp.sum() / max(d.pred.sum(), 1), "f1": f1(d),
              "count_error_pct": 100 * (d.pred - d.true).abs().sum() / d.true.sum()})
S = pd.DataFrame(S); S.round(4).to_csv(f"{OUT}/verifier_{TYPE}_summary.csv", index=False)
pd.set_option("display.width", 220); print(S.pivot_table(index=["version", "method"], columns="group", values=["f1", "count_error_pct"]).round(3).to_string())
rng = np.random.default_rng(1); B = []                                  # bootstrap over sessions / recordings: filter for all minus as now
for v in V14:
    for g in ["All"] + sorted(R.group.unique()):
        d = R[R.version == v] if g == "All" else R[(R.version == v) & (R.group == g)]; us = d.unit.unique(); W = {m: d[d.method == m].set_index("file") for m in ("as now", "filter for all", "confidence")}
        idx = {u: W["as now"].index[W["as now"].unit == u].values for u in us}; z = []
        for _ in range(2000):
            fl = np.concatenate([idx[u] for u in rng.choice(us, len(us))]); r = []
            for m in ("filter for all", "as now"):
                x = W[m].loc[fl]; r.append((2 * x.tp.sum() / (x.true.sum() + x.pred.sum()), 100 * (x.pred - x.true).abs().sum() / max(x.true.sum(), 1)))
            z.append((r[0][0] - r[1][0], r[0][1] - r[1][1]))
        z = np.array(z) * [100, 1]
        B.append({"version": v, "group": g, "f1_x100_all_minus_now": f"{z[:, 0].mean():+.2f} ({np.percentile(z[:, 0], 2.5):+.2f} to {np.percentile(z[:, 0], 97.5):+.2f})",
                  "count_error_pts_all_minus_now": f"{z[:, 1].mean():+.2f} ({np.percentile(z[:, 1], 2.5):+.2f} to {np.percentile(z[:, 1], 97.5):+.2f})"})
B = pd.DataFrame(B); B.to_csv(f"{OUT}/verifier_{TYPE}_bootstrap.csv", index=False); print(B.to_string(index=False))
