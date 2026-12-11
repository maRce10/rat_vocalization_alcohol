"""v11, one-time test: current SqueakID (0.8.0 models) vs the final candidate, on the TEST recordings (9 sessions never used to
choose anything in v6-v11), only the 18 annotated ones (the other 18 were never annotated and do contain calls). Four pipelines, same SqueakID engine for everything else (spectrogram, decoding, piece CNN, rule):
  current           detector full0                       + call CNN full0 (0.7) + rule (0.3)
  det_avg           mean of detector full0 and v11 aug   + call CNN full0
  cls_eff           detector full0                       + v11 full_soft_eff (0.7) + rule (0.3)
  candidate         mean of both detectors               + v11 full_soft_eff
Matching with the manual calls: one to one, IoU >= 0.5. Bootstrap over test sessions for the differences.
Usage: python v11_test.py -> output/v11_final/test_*.csv"""
import os, sys, json
sys.argv = ["x"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v7_overnight import Multi, images, batch, P
import v7_overnight as m7
sys.path.insert(0, os.path.expanduser("~/Dropbox/software/SqueakID/usvtools/inst/python"))
import usvdetect as U
import numpy as np, pandas as pd, torch

O11 = os.path.join(P, "output/v11_final"); W = os.path.expanduser("~/perch_work/v11"); MD = os.path.expanduser("~/Dropbox/software/SqueakID/usvtools/dist/modelos_usv")
split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv")); test = split[(split.set == "test") & (split.n > 0)]; files = test.flac.tolist()
su = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"), usecols=["sound.files", "start", "end", "call_id"])
lab = pd.read_csv(os.path.join(P, "data/processed/call_level_features.csv"), usecols=["call_id", "subtype"])
su = su[su["sound.files"].isin(files)].merge(lab, on="call_id"); g = su.groupby("call_id")
G = pd.DataFrame({"file": g["sound.files"].first(), "start": g.start.min(), "end": g.end.max(), "subtype": g.subtype.first().str.replace("[- ]", ".", regex=True)}).reset_index(drop=True)
print(len(files), "test recordings,", G.file.nunique(), "with calls,", len(G), "manual calls", flush=True)

det = U.Detector(MD, device="cuda"); cur_det = det.dets
aug = U._load(U.Net(), f"{W}/detector_aug.pt", "cuda")
ck = torch.load(f"{W}/full_soft_eff.pt", map_location="cpu"); assert ck["classes"] == list(m7.LAB) == list(U.LAB), (ck["classes"], U.LAB)
eff = Multi([1], "effnet", False).to("cuda"); eff.load_state_dict(ck["state"]); eff.eval()

def eff_probs(calls):
    if not len(calls): return np.zeros((0, len(U.LAB)), np.float32)
    X, T = images(min_win=0.100, pad=0.010, C=calls.reset_index(drop=True)); X = X.to("cuda"); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 256): o.append(torch.softmax(eff([batch(X, T, np.arange(i, min(i + 256, len(X))), False, None, False)])[0].float(), 1).cpu().numpy())
    return np.concatenate(o)

rows = []
for n_, f in enumerate(files):
    x = U._read(os.path.join(m7.AUDIO_DIR, f)); sp = det.spectrogram(x); sp[det.out_rows] = 0
    det.dets = cur_det; p1 = det.frame_probs(sp); det.dets = [aug]; p2 = det.frame_probs(sp)
    for dname, p in (("full0", p1), ("avg", (p1 + p2) / 2)):
        u = det.decode_units(p)
        if not len(u): continue
        Iu, Tu = det.windows(x, u.start.values, u.end.values, min_win=0.100, nt=196, pad=0.010); pc = det.cnn_probs(det.subs, Iu, Tu)
        pdt = u[[f"det_p_{c}" for c in U.CLASSES]].values; pa = (pdt / pdt.sum(1, keepdims=True) + pc) / 2; u["t"] = np.array(U.CLASSES)[pa.argmax(1)]
        c = u.groupby("call").agg(start=("call_start", "first"), end=("call_end", "first"), seq=("t", "-".join)).reset_index(); c["rule"] = c.seq.map(U.rule)
        R = np.stack([(c.rule == l).values for l in U.LAB], 1).astype(float)
        Ik, Tk = det.windows(x, c.start.values, c.end.values, min_win=0.200, nt=256, pad=0.020); pk = det.cnn_probs(det.calls, Ik, Tk)
        pe = eff_probs(c.assign(file=f)[["file", "start", "end"]])
        for cname, q in (("full0", pk), ("eff", pe)):
            name = {("full0", "full0"): "current", ("avg", "full0"): "det_avg", ("full0", "eff"): "cls_eff", ("avg", "eff"): "candidate"}[(dname, cname)]
            rows.append(c[["start", "end"]].assign(file=f, method=name, subtype=np.array(U.LAB)[(0.7 * q + 0.3 * R).argmax(1)]))
    print(f"{n_ + 1}/{len(files)} {f}", flush=True)
D = pd.concat(rows, ignore_index=True); D.to_csv(f"{O11}/test_raw.csv", index=False); D["g_idx"] = -1

for (m, f), d in D.groupby(["method", "file"]):                          # one-to-one matching, IoU >= 0.5
    g_ = G[G.file == f]
    if not len(g_): continue
    it = np.clip(np.minimum(d.end.values[:, None], g_.end.values) - np.maximum(d.start.values[:, None], g_.start.values), 0, None)
    iou = it / (np.maximum(d.end.values[:, None], g_.end.values) - np.minimum(d.start.values[:, None], g_.start.values)); a, b = set(), set()
    for j in np.argsort(-iou, axis=None):
        i1, i2 = np.unravel_index(j, iou.shape)
        if iou[i1, i2] < 0.5: break
        if i1 in a or i2 in b: continue
        a.add(i1); b.add(i2); D.loc[d.index[i1], "g_idx"] = g_.index[i2]
D["ok"] = (D.g_idx >= 0) & (D.subtype.values == G.subtype.reindex(D.g_idx).values)
D.to_csv(f"{O11}/test_detections.csv", index=False)
ses = dict(zip(test.flac, test.session)); D["session"] = D.file.map(ses); G["session"] = G.file.map(ses)
ME = ["current", "det_avg", "cls_eff", "candidate"]

def stats(d, gg):
    n_m = (d.g_idx >= 0).sum(); n_ok = d.ok.sum()
    return dict(manual=len(gg), detected=len(d), matched=n_m, recall=n_m / len(gg), precision=n_m / max(len(d), 1), f1=2 * n_m / (len(gg) + len(d)),
                subtype_acc_matched=n_ok / max(n_m, 1), found_and_correct=n_ok / len(gg))
S = pd.DataFrame([{"method": m, **stats(D[D.method == m], G)} for m in ME]); print(S.round(4).to_string(index=False), flush=True)
S.round(4).to_csv(f"{O11}/test_summary.csv", index=False)

# counts per recording and subtype (what a user gets out of the program)
tc = G.groupby(["file", "subtype"]).size().rename("true"); cc = []
for m in ME:
    pc = D[D.method == m].groupby(["file", "subtype"]).size().rename("pred"); t = pd.concat([tc, pc], axis=1).fillna(0)
    t = t.reindex(pd.MultiIndex.from_product([files, list(U.LAB)], names=["file", "subtype"]), fill_value=0).reset_index().assign(method=m); cc.append(t)
CC = pd.concat(cc); CC.to_csv(f"{O11}/test_counts_per_recording_and_subtype.csv", index=False)
def overlap(t):                                                           # mean over recordings with calls of sum(min(prop true, prop pred))
    o = []
    for f, d in t.groupby("file"):
        if d.true.sum() == 0: continue
        o.append(np.minimum(d.true / d.true.sum(), d.pred / max(d.pred.sum(), 1)).sum())
    return np.mean(o)
cong = pd.DataFrame([{"method": m, "total_abs_error_calls": float(CC[CC.method == m].groupby("file")[["true", "pred"]].sum().diff(axis=1).pred.abs().sum()),
                      "cell_abs_error": float((CC[CC.method == m].true - CC[CC.method == m].pred).abs().sum()), "mean_prop_overlap": overlap(CC[CC.method == m])} for m in ME])
print(cong.round(4).to_string(index=False), flush=True); cong.round(4).to_csv(f"{O11}/test_count_agreement.csv", index=False)

# bootstrap over the 9 test sessions: candidate (and the two halves) minus current
rng = np.random.default_rng(11); us = test.session.unique(); B = []
for _ in range(2000):
    s = rng.choice(us, len(us)); dd = pd.concat([D[D.session == k] for k in s]); gg = pd.concat([G[G.session == k] for k in s])
    st = {m: stats(dd[dd.method == m], gg) for m in ME}; B.append({f"{m}_{k}": st[m][k] - st["current"][k] for m in ME[1:] for k in ("f1", "subtype_acc_matched", "found_and_correct")})
B = pd.DataFrame(B); ci = pd.DataFrame({"mean": B.mean(), "low": B.quantile(0.025), "high": B.quantile(0.975)}) * 100
print(ci.round(2).to_string(), flush=True); ci.round(2).to_csv(f"{O11}/test_bootstrap_vs_current.csv")
