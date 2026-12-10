"""False-positive filter for the call counters (analogue of the ohun random forest): a second stage that decides, for
each detection of the light counter, whether it is a call or a false positive, from ~25 measurements of the detection
(network probabilities, acoustic measures of the spectrogram, signal-to-noise against the surrounding noise, density
of neighbouring detections, bedding yes/no).

Training candidates must contain realistic false positives, so they come from out-of-fold detections: the training
recordings (those used to train the installed counter: TR2 of v4_count.py) are split in 4 folds (C3188 by session, old
recordings one group each); in each fold a counter is retrained on the other folds (same recipe as phase 2 of
v4_count.py) and run on the held-out fold with the installed thresholds and no confidence filter. Each candidate is
labelled true/false by temporal IoU >= 0.5 with the curated annotations. A random forest (and, for reference, a
logistic regression and gradient boosting) is trained on these candidates; the probability threshold is chosen by
maximising F1 on grouped cross-validated predictions (recall counts all annotated calls, including those the counter
missed).

Test: installed counter (pair of nets, as in the program) on the test recordings; baseline = installed confidence
filter (mean activity probability >= conf) vs. the verifier. Same matching / scoring as v4_count.py.

  TYPE=50 : count50_full (installed 50-kHz counter)    TYPE=22 : count22_band (installed 22-kHz counter)
Output: ~/perch_work/v5/{TAG}_fold{k}.pt, {TAG}_cands_*.pkl, {TAG}_verifier.joblib; output/v5_verifier/
"""
import os, sys, pickle
TYPE = os.environ.get("TYPE", "50"); os.environ["TYPE"] = TYPE
os.environ["BAND"] = "full" if TYPE == "50" else "band"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, "v4_count.py")).read()
exec(_src[:_src.index("\n# phase 1:")])                        # data, spectrograms, train(), dets(), score(), TR2, TESTS
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import joblib
V5 = os.path.expanduser("~/perch_work/v5"); os.makedirs(V5, exist_ok=True)
OUT5 = os.path.join(P, "output/v5_verifier"); os.makedirs(OUT5, exist_ok=True)
TH = json.load(open(os.path.join(V4, TAG + "_thresholds.json"))); ta, to, conf = TH["thr_activity"], TH["thr_onset"], TH["conf"]
print(TAG, "installed thresholds", TH, flush=True)

# groups (C3188: session; old recordings: one group each) and bedding flag
sess = dict(zip(split.flac, split.session)) if "session" in split else {}
bed = dict(zip(rec["sound.files"], rec.bedding.astype(str).str.lower().isin(["true", "1", "yes", "si", "sí"])))
grp = lambda f: str(sess.get(f, f))

# full-band spectrogram for the acoustic measures (the 22-kHz model sees a band-passed copy)
RF_KHZ = row_to_freq(np.arange(NF))
INB = (RF_KHZ >= 25) if TYPE == "50" else ((RF_KHZ >= 15) & (RF_KHZ <= 35))
OFFB = ~INB if TYPE == "50" else (RF_KHZ > 40)
def full_spec(f):
    if not OUT_ROWS.any(): return spec[f]
    return file_spectrogram_long(paths[f])

FEATS = ["dur_ms", "p_mean", "p_max", "p_min", "p_std", "on_max", "off_max", "amp_mean", "amp_max", "amp_std",
         "pf_mean", "pf_std", "pf_range", "pf_slope", "pf_jump", "ctx_amp", "snr", "ctx_p", "entropy", "bw_khz",
         "offband", "n_2s", "gap_prev", "gap_next", "bedding"]
def features(f, p, c):
    S = full_spec(f); T = S.shape[1]; rows = []
    a_ = np.clip(np.round(time_to_frame(c.start.values)).astype(int), 0, T - 1); b_ = np.clip(np.round(time_to_frame(c.end.values)).astype(int), a_ + 1, T)
    st = c.start.values; rfb = RF_KHZ[INB]
    for i, (a, b) in enumerate(zip(a_, b_)):
        X = S[:, a:b].astype(np.float32); Xb = X[INB]; fm = Xb.max(0); pk = rfb[Xb.argmax(0)]; pr = p[0, a:b]
        ctx = np.r_[np.arange(max(a - 150, 0), max(a - 20, 0)), np.arange(min(b + 20, T), min(b + 150, T))]
        ctx_amp = np.median(S[INB][:, ctx].max(0)) if len(ctx) else fm.mean()
        ms = Xb.mean(1); q = ms - ms.min() + 1e-6; q /= q.sum()
        rows.append([(b - a) * HOP_S * 1000, pr.mean(), pr.max(), pr.min(), pr.std(),
                     p[1, max(a - 3, 0):a + 4].max(), p[2, max(b - 4, 0):b + 3].max(),
                     fm.mean() / 255, fm.max() / 255, fm.std() / 255,
                     pk.mean(), pk.std(), pk.max() - pk.min(), np.polyfit(np.arange(len(pk)), pk, 1)[0] if len(pk) > 1 else 0.0,
                     np.median(np.abs(np.diff(pk))) if len(pk) > 1 else 0.0,
                     ctx_amp / 255, (fm.mean() - ctx_amp) / 255, p[0, ctx].mean() if len(ctx) else 0.0,
                     -(q * np.log(q)).sum() / np.log(len(q)), (ms > ms.max() - 15).sum() * np.abs(np.diff(rfb)).mean(),
                     (X[OFFB].max(0).mean() - fm.mean()) / 255,
                     ((st > st[i] - 2) & (st < st[i] + 2)).sum() - 1,
                     min(st[i] - st[i - 1], 10) if i > 0 else 10.0, min(st[i + 1] - st[i], 10) if i < len(st) - 1 else 10.0,
                     float(bed.get(f, False))])
    return pd.DataFrame(rows, columns=FEATS)

def candidates(net, fl):
    out = []
    for f in fl:
        p = probs(net, f); c = decode_calls(p, ta, to)
        if not len(c): continue
        c = pd.concat([c, features(f, p, c)], axis=1); c["sound.files"] = f
        gt = gt_calls([f]).reset_index(drop=True); c["tp"] = False
        if len(gt): c.loc[[i for i, _, _ in match(c, gt)], "tp"] = True
        out.append(c)
    return pd.concat(out, ignore_index=True)

# out-of-fold candidates on the training recordings
G_ = np.array([grp(f) for f in TR2]); FOLDS = list(GroupKFold(4).split(TR2, groups=G_))
oof = []
for k, (itr, ite) in enumerate(FOLDS):
    cp = os.path.join(V5, f"{TAG}_cands_fold{k}.pkl")
    if os.path.exists(cp): oof.append(pickle.load(open(cp, "rb"))); continue
    mp = os.path.join(V5, f"{TAG}_fold{k}.pt")
    if os.path.exists(mp): net = LightNet().to(dev); net.load_state_dict(torch.load(mp))
    else: net = train([TR2[i] for i in itr], STEPS2, 21 + k, False); torch.save(net.state_dict(), mp)
    c = candidates(net, [TR2[i] for i in ite]); c["fold"] = k; pickle.dump(c, open(cp, "wb")); oof.append(c)
    print(f"fold {k}: {len(ite)} recordings, {len(c)} candidates, {c.tp.mean():.2f} true", flush=True)
oof = pd.concat(oof, ignore_index=True)
N_GT = len(gt_calls(TR2))

# installed counter (pair of nets) on the test recordings
class Pair:
    def __init__(self, a, b): self.a, self.b = a, b
_probs = probs
def probs(net, f, *a, **k):
    if isinstance(net, Pair): return (_probs(net.a, f, *a, **k) + _probs(net.b, f, *a, **k)) / 2
    return _probs(net, f, *a, **k)
tp_ = os.path.join(V5, f"{TAG}_cands_test.pkl")
if os.path.exists(tp_): test = pickle.load(open(tp_, "rb"))
else:
    n1, n2 = LightNet().to(dev), LightNet().to(dev)
    n1.load_state_dict(torch.load(os.path.join(V4, TAG + "_tr.pt"))); n2.load_state_dict(torch.load(os.path.join(V4, TAG + "_trval.pt")))
    test = candidates(Pair(n1, n2), [f for _, fl in TESTS for f in fl]); pickle.dump(test, open(tp_, "wb"))

# classifiers: grouped CV predictions on the OOF candidates -> threshold; final fit on all OOF candidates
MODELS = {"random_forest": lambda: RandomForestClassifier(500, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=1),
          "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=1),
          "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))}
X, y, g = oof[FEATS].values, oof.tp.values, oof["sound.files"].map(grp).values
f1_at = lambda keep, tp, n_gt: 2 * (tp & keep).sum() / (n_gt + keep.sum())
R, thr = [], {}
R.append({"model": "installed confidence filter", "set": "OOF (training recordings)", "threshold": conf,
          "f1": f1_at(oof.p_mean.values >= conf, y, N_GT), "kept": int((oof.p_mean >= conf).sum())})
R.append({"model": "no filter", "set": "OOF (training recordings)", "threshold": 0, "f1": f1_at(np.ones(len(y), bool), y, N_GT), "kept": len(y)})
cvp = {}
for name, mk in MODELS.items():
    pr = np.zeros(len(y))
    for itr, ite in GroupKFold(5).split(X, y, g): m = mk().fit(X[itr], y[itr]); pr[ite] = m.predict_proba(X[ite])[:, 1]
    grid = np.round(np.arange(0.1, 0.91, 0.025), 3); f1s = [f1_at(pr >= t, y, N_GT) for t in grid]
    thr[name] = float(grid[int(np.argmax(f1s))]); cvp[name] = pr
    R.append({"model": name, "set": "OOF (training recordings)", "threshold": thr[name], "f1": max(f1s), "kept": int((pr >= thr[name]).sum())})
    print(name, "CV threshold", thr[name], "F1", round(max(f1s), 3), flush=True)
fits = {name: mk().fit(X, y) for name, mk in MODELS.items()}
joblib.dump({"models": fits, "thresholds": thr, "features": FEATS, "TH": TH}, os.path.join(V5, f"{TAG}_verifier.joblib"))

def sc(d, fl): return score(d.reset_index(drop=True), fl)[0]
for tset, fl in TESTS:
    d = test[test["sound.files"].isin(fl)]
    R.append({"model": "no filter", "set": tset, **sc(d, fl)})
    R.append({"model": "installed confidence filter", "set": tset, "threshold": conf, **sc(d[d.p_mean >= conf], fl)})
    for name, m in fits.items():
        pr = m.predict_proba(d[FEATS].values)[:, 1]
        R.append({"model": name, "set": tset, "threshold": thr[name], **sc(d[pr >= thr[name]], fl)})
R = pd.DataFrame(R); R.round(4).to_csv(os.path.join(OUT5, f"results_{TAG}.csv"), index=False)
imp = pd.Series(fits["random_forest"].feature_importances_, FEATS).sort_values(ascending=False)
imp.round(4).to_csv(os.path.join(OUT5, f"importance_{TAG}.csv"))
# false positives by test set: how many each filter removes
pd.set_option("display.width", 250)
print(R[["model", "set", "threshold", "recall", "precision", "f1", "count_ccc", "kept"]].round(3).to_string())
print(imp.round(3).to_string())
