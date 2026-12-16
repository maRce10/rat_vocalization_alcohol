"""v14, final: the 50-kHz counter with the gentle impact filter and the false-positive filter on every recording (no bedding
option), trained on all training recordings, and the ONE-TIME test on the test recordings against the counter installed in
SqueakID 0.8.0 (run through the program's own code, with the bedding option set as the recordings are).
New counter: pair of networks (as installed) trained with the gentle filter (v14_counter.py, version gfilt), seeds 7 and 8.
Thresholds (activity, onset) and the false-positive filter come from the out-of-fold predictions of gfilt on the training
recordings (oof_50_gfilt.pkl): logistic regression on the 24 measurements, threshold by grouped cross-validation.
Test recordings: curated set, split == test, with annotated calls. Matching: one to one, overlap / union >= 0.5.
Output: output/v14_final/test_summary.csv, test_per_recording.csv, test_bootstrap.csv; ~/perch_work/v14/final_gfilt_{1,2}.pt"""
import os, sys, pickle, json
sys.argv = ["x"]; os.environ["TYPE"] = "50"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_v = open(os.path.join(HERE, "v14_verifier.py")).read(); exec(_v[_v.index("import os, sys, pickle"):_v.index("rows_all = []")])   # data, nets, features()
sys.path.insert(0, "/home/m/Dropbox/software/SqueakID/usvtools/inst/python"); import usvdetect
MODELS = "/home/m/Dropbox/software/SqueakID/usvtools/dist/modelos_usv"; OF = os.path.join(P, "output/v14_final"); os.makedirs(OF, exist_ok=True)

# 1. thresholds and false-positive filter from the out-of-fold predictions (training recordings only)
PR = pickle.load(open(f"{W14}/oof_50_gfilt.pkl", "rb"))
ta, to = max([(a, o) for a in (0.3, 0.4, 0.5, 0.6, 0.7) for o in (0.5, 0.7, 0.9, 1.01)], key=lambda t: f1(per_rec(PR, FILES, *t, 0.0)))
out = []
for f in FILES:
    c = decode(PR[f], ta, to)
    if len(c): c = pd.concat([c.drop(columns="p_mean"), features(f, PR[f], c)], axis=1); c["file"] = f; c["tp"] = matched(c, GT.get(f, pd.DataFrame(columns=["start", "end"]))); out.append(c)
C = pd.concat(out, ignore_index=True); C["unit"] = C.file.map(UNIT); cv = np.zeros(len(C))
for a, b in GroupKFold(5).split(C, groups=C.unit): cv[b] = logit().fit(C[FEATS].values[a], C.tp.values[a]).predict_proba(C[FEATS].values[b])[:, 1]
tv = best_thr(C, cv, FILES, np.round(np.arange(0.1, 0.91, 0.025), 3)); VER = logit().fit(C[FEATS].values, C.tp.values)
print(f"thresholds: activity {ta}, onset {to}; false-positive filter {tv} (cross-validated F1 {f1_keep(C, cv >= tv, FILES):.4f})", flush=True)

# 2. the two networks, on all training recordings
nets = []
for k, seed in enumerate((7, 8)):
    fp = f"{W14}/final_gfilt_{k + 1}.pt"; n = LightNet().to(dev)
    if os.path.exists(fp): n.load_state_dict(torch.load(fp))
    else: t1 = time.time(); n = train(FILES, "gentle", False, seed); torch.save(n.state_dict(), fp); print(f"net {k + 1}: {(time.time() - t1) / 60:.1f} min", flush=True)
    nets.append(n.eval())
json.dump({"thr_activity": ta, "thr_onset": to, "verifier_threshold": tv, "features": FEATS, "coef": VER[-1].coef_[0].tolist(), "intercept": float(VER[-1].intercept_[0]),
           "mean": VER[0].mean_.tolist(), "scale": VER[0].scale_.tolist(), "band_khz": list(BAND), "filter": "gentle impact filter"}, open(f"{W14}/final_gfilt.json", "w"))

# 3. one-time test
tr_ = pd.read_csv(f"{CUR}/recordings.csv"); tr_ = tr_[(tr_.split == "test") & (tr_.n_calls > 0)].reset_index(drop=True)
TF = tr_["sound.files"].tolist(); TSRC = dict(zip(TF, tr_.source)); TGRP = {f: GROUP[s] for f, s in TSRC.items()}
TUNIT = dict(zip(TF, np.where(tr_.source == "c3188", tr_.session, tr_["sound.files"])))
TGT = {f: g[["start", "end"]].reset_index(drop=True) for f, g in pd.read_csv(f"{CUR}/calls.csv").groupby("sound.files") if f in set(TF)}
print(f"test: {len(TF)} recordings, {sum(len(g) for g in TGT.values())} calls", flush=True)
rows, dets = [], []
inst = {b: usvdetect.CallDetector(MODELS, "cuda", call_type="50", bedding=b) for b in (True, False)}
for f in TF:
    path = os.path.join(DIRS[TSRC[f]], f); g = TGT.get(f, pd.DataFrame(columns=["start", "end"]))
    d0, _ = inst[bool(tr_.bedding[tr_["sound.files"] == f].iloc[0])].process(path); d0 = d0 if d0 is not None else pd.DataFrame(columns=["start", "end"])
    spec[f] = spectrogram(path); p = (probs(nets[0], f, "gentle").astype(np.float32) + probs(nets[1], f, "gentle").astype(np.float32)) / 2
    c = decode(p, ta, to)
    if len(c): c = pd.concat([c.drop(columns="p_mean"), features(f, p, c)], axis=1); c = c[VER.predict_proba(c[FEATS].values)[:, 1] >= tv].reset_index(drop=True)
    for name, d in (("SqueakID 0.8.0 (bedding option)", d0), ("gentle filter, no bedding option", c)):
        d = d[["start", "end"]].astype(float).reset_index(drop=True); tp = matched(d, g)
        rows.append({"counter": name, "file": f, "group": TGRP[f], "unit": TUNIT[f], "true": len(g), "pred": len(d), "tp": int(tp.sum())}); dets.append(d.assign(counter=name, file=f, tp=tp))
    print(f"{TGRP[f]:15s} {f:28s} true {len(g):5d}  installed {rows[-2]['pred']:5d} ({rows[-2]['tp']})  new {rows[-1]['pred']:5d} ({rows[-1]['tp']})", flush=True)
    del spec[f]
R = pd.DataFrame(rows); R.to_csv(f"{OF}/test_per_recording.csv", index=False); pd.concat(dets).to_csv(f"{OF}/test_detections.csv", index=False)
S = []
for (cn, gr), d in pd.concat([R.assign(group="All"), R]).groupby(["counter", "group"]):
    S.append({"counter": cn, "group": gr, "recordings": len(d), "calls": int(d.true.sum()), "recall": d.tp.sum() / d.true.sum(), "precision": d.tp.sum() / max(d.pred.sum(), 1),
              "f1": f1(d), "count_error": int((d.pred - d.true).abs().sum()), "count_error_pct": 100 * (d.pred - d.true).abs().sum() / d.true.sum()})
S = pd.DataFrame(S); S.round(4).to_csv(f"{OF}/test_summary.csv", index=False); pd.set_option("display.width", 220); print(S.round(3).to_string(index=False))
rng = np.random.default_rng(1); B = []
for gr in ["All"] + sorted(R.group.unique()):
    d = R if gr == "All" else R[R.group == gr]; us = d.unit.unique(); W = {cn: d[d.counter == cn].set_index("file") for cn in d.counter.unique()}
    a_, b_ = "gentle filter, no bedding option", "SqueakID 0.8.0 (bedding option)"; idx = {u: W[b_].index[W[b_].unit == u].values for u in us}; z = []
    for _ in range(2000):
        fl = np.concatenate([idx[u] for u in rng.choice(us, len(us))]); r = []
        for cn in (a_, b_): x = W[cn].loc[fl]; r.append((200 * x.tp.sum() / (x.true.sum() + x.pred.sum()), 100 * (x.pred - x.true).abs().sum() / x.true.sum()))
        z.append((r[0][0] - r[1][0], r[0][1] - r[1][1]))
    z = np.array(z); B.append({"group": gr, "units": len(us), "f1_x100_new_minus_installed": f"{z[:, 0].mean():+.2f} ({np.percentile(z[:, 0], 2.5):+.2f} to {np.percentile(z[:, 0], 97.5):+.2f})",
                               "count_error_pts_new_minus_installed": f"{z[:, 1].mean():+.2f} ({np.percentile(z[:, 1], 2.5):+.2f} to {np.percentile(z[:, 1], 97.5):+.2f})"})
B = pd.DataFrame(B); B.to_csv(f"{OF}/test_bootstrap.csv", index=False); print(B.to_string(index=False))
