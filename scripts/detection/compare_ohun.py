"""Compare the installed light counters (usvtools 0.3.0) with the 2021 ohun models (energy detector + random forest)
on the same test recordings and time windows, against the same curated labels (rat_usv_training_data calls.csv /
calls_22khz.csv). ohun detections and their out-of-bag random-forest predictions were exported from
rat_ultrasonic_vocalizations/data/processed/data_and_model_random_forest_*.RDS (and the 22-kHz bedding model in
rat_usv_training_data/output/models/ohun_2021). No-bedding ohun ran on 5-min cuts <rec>-<k>.wav (cut k starts at
(k-1)*300 s); evaluation windows = the cuts of the test recordings. Matching: temporal IoU >= 0.5 (as in all model
evaluations) and, for reference, any overlap (closer to ohun's diagnose_detection). Output: output/compare_ohun/."""
import os, sys, numpy as np, pandas as pd
EXP = sys.argv[1]                                           # folder with the exported ohun CSVs
TD = os.path.expanduser("~/Dropbox/Projects/rat_usv_training_data"); A = os.path.join(TD, "data/raw/audio")
ROOT = os.path.expanduser("~/Dropbox/Projects/rat_vocalization_alcohol"); OUT = os.path.join(ROOT, "output/compare_ohun"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "usvtools/inst/python")); import usvdetect as u
M = os.path.join(ROOT, "usvtools/dist/modelos_usv")
rec = pd.read_csv(os.path.join(TD, "data/processed/recordings.csv"))
lab = {"50": pd.read_csv(os.path.join(TD, "data/processed/calls.csv")), "22": pd.read_csv(os.path.join(TD, "data/processed/calls_22khz.csv"))}
test = {s: sorted(rec[(rec.source == s) & (rec.split == "test")]["sound.files"]) for s in ("no_bedding", "bedding")}

def match(pred, gt, min_iou):
    n = 0
    for f in set(gt["sound.files"]) & set(pred["sound.files"]):
        P_, G_ = pred[pred["sound.files"] == f], gt[gt["sound.files"] == f]
        ps, pe, gs, ge = P_.start.values[:, None], P_.end.values[:, None], G_.start.values[None], G_.end.values[None]
        inter = np.clip(np.minimum(pe, ge) - np.maximum(ps, gs), 0, None); iou = inter / (np.maximum(pe, ge) - np.minimum(ps, gs))
        if min_iou == 0: iou = np.where(inter > 0, iou + 1e-9, 0)
        cand = np.argwhere(iou >= max(min_iou, 1e-12)); cand = cand[np.argsort(-iou[cand[:, 0], cand[:, 1]])]; up, ug = set(), set()
        for i, j in cand:
            if i in up or j in ug: continue
            up.add(i); ug.add(j); n += 1
    return n

def join5(d):                                               # join detections < 5 ms apart (as the counters do)
    out = []
    for f, g in d.sort_values(["sound.files", "start"]).groupby("sound.files"):
        cur = None
        for s, e in zip(g.start, g.end):
            if cur and s - cur[2] < 0.005: cur[2] = max(cur[2], e)
            else:
                if cur: out.append(cur)
                cur = [f, s, e]
        if cur: out.append(cur)
    return pd.DataFrame(out, columns=["sound.files", "start", "end"])

def ohun(name):
    d = pd.read_csv(os.path.join(EXP, name + ".csv")); d = d[d.pred == "true.positive"].copy()
    k = d["sound.files"].str.extract(r"^T\d+-(\d+)\.wav$")[0]          # no-bedding 5-min cuts (bedding: TH-xx.wav, whole files)
    off = np.where(k.notna(), (k.fillna(1).astype(float) - 1) * 300, 0)
    d["sound.files"] = d["sound.files"].str.replace(r"^(T\d+)-\d+\.wav$", r"\1.wav", regex=True).str.replace(".wav", ".flac", regex=False)
    d["start"] += off; d["end"] += off; return d[["sound.files", "start", "end"]]

# evaluation windows
cuts = set()
for n in ("o22_nobed", "o55_nobed"): cuts |= set(pd.read_csv(os.path.join(EXP, n + ".csv"))["sound.files"])
cuts |= set(pd.read_csv(os.path.join(EXP, "split_nobed.csv"))["sound.files"])
win = []
for c in cuts:
    f, k = c.rsplit("-", 1); f += ".flac"; k = int(k.split(".")[0])
    if f in test["no_bedding"]: win.append((f, (k - 1) * 300.0, k * 300.0))
for f in test["bedding"]: win.append((f, 0.0, 1e9))
W = pd.DataFrame(win, columns=["sound.files", "w0", "w1"])
def inwin(d):
    m = d.merge(W, on="sound.files"); m = m[(m.start >= m.w0) & (m.start < m.w1)]
    return m[["sound.files", "start", "end"]].reset_index(drop=True)

# new counters on the test recordings
new = {}
for ct in ("50", "22"):
    p = os.path.join(OUT, f"new_{ct}.csv")
    if not os.path.exists(p):
        det = u.CallDetector(M, call_type=ct); rows = []
        for src in ("no_bedding", "bedding"):
            for f in test[src]:
                c, _ = det.process(os.path.join(A, src, f))
                if c is not None: rows.append(c.assign(**{"sound.files": f}))
                print(ct, f, 0 if c is None else len(c), flush=True)
        pd.concat(rows)[["sound.files", "start", "end"]].to_csv(p, index=False)
    new[ct] = pd.read_csv(p)

R = []
for src, fl in test.items():
    for ct in ("50", "22"):
        gt = inwin(lab[ct][lab[ct]["sound.files"].isin(fl)])
        oname = {"50": "o55", "22": "o22"}[ct] + ("_nobed" if src == "no_bedding" else "_bed")
        cand = {"new counter (installed)": new[ct], "ohun (energy detector + random forest)": ohun(oname),
                "ohun, detections < 5 ms apart joined": join5(ohun(oname))}
        if oname == "o22_bed": cand["ohun balanced random forest"] = ohun("o22_bed_balanced")
        for nm, d in cand.items():
            d = inwin(d[d["sound.files"].isin(fl)])
            for crit, thr in (("IoU >= 0.5", 0.5), ("any overlap", 0)):
                m = match(d, gt, thr)
                R.append({"set": src, "call_type": ct + " kHz", "model": nm, "criterion": crit, "n_recordings": len(set(W[W["sound.files"].isin(fl)]["sound.files"])),
                          "minutes": round(sum(min(w1, rec.set_index("sound.files").duration_s[f]) - w0 for f, w0, w1 in W[W["sound.files"].isin(fl)].itertuples(index=False)) / 60, 1),
                          "annotated": len(gt), "detected": len(d), "matched": m,
                          "recall": round(m / max(len(gt), 1), 3), "precision": round(m / max(len(d), 1), 3), "f1": round(2 * m / max(len(gt) + len(d), 1), 3)})
R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, "compare_ohun.csv"), index=False)
pd.set_option("display.width", 250); print(R.to_string(index=False))
