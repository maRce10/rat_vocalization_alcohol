"""Automatic detection + subtype classification of 50-kHz USVs in new recordings (best pipeline).

  1. frame_detector_v2 (CNN + GRU on the 250 kHz spectrogram): finds sub-units, joins them into calls
     (5-ms rule) and splits calls into sub-units (onset peaks)
  2. sub-unit CNN (time-mask ResNet18) + detector class probabilities (average) -> flat / trill / complex
  3. call CNN (ResNet18 on the whole call) fused with the sub-unit sequence rule (w = 0.7) -> 8 subtypes
Ensemble: every model set listed in usv_models.txt is applied and the probabilities are averaged (default: 4 sets
trained on the 60 train + val recordings of the 2019 alcohol self-administration study, v3_full.py;
test set: recall 0.94, precision 0.91, subtype accuracy 0.845, kappa 0.77).
Recordings must be 250 kHz (wav or flac).

Outputs in <out_dir>: calls.csv, subunits.csv, subtype_counts.csv and one Raven selection table per
recording (calls; the subtype is in the 'subtype' column).

Usage: python usv_pipeline.py <audio_dir> <out_dir>
"""
import sys, os, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision, soundfile as sf
from scipy.signal import stft
from scipy.ndimage import zoom

HERE = os.path.dirname(os.path.abspath(__file__))
audio_dir, out_dir = sys.argv[1], sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
FUSION_W = 0.7

# reuse model / decoding / rule definitions without loading any training spectrogram
fd = open(os.path.join(HERE, "frame_detector_v2.py")).read()
fd = fd.replace("for _, r in split.iterrows():", "for _, r in split.iloc[:0].iterrows():").replace('tr_len = np.array([spec[f].shape[1] for f in files["train"]], float)', "")
sys.argv = ["x", out_dir]
exec(fd[:fd.index("# ---------------- training")])
cc = open(os.path.join(HERE, "call_cnn_combo.py")).read()
dev = "cuda"
exec(cc[cc.index("# ---------------- spectrogram windows"):cc.index("# ---------------- 1. call CNN")])
exec(cc[cc.index("def decode_units(p):"):cc.index("def detected(fl):")])
LAB = sorted(su.subtype.unique())

# ensemble: every model set listed in usv_models.txt (detector, sub-unit CNN, call CNN); probabilities are averaged
_ms = [l.split() for l in open(os.path.join(HERE, "usv_models.txt")) if l.strip() and not l.startswith("#")]
dets, sub_nets, call_nets = [], [], []
for _d, _s, _c in _ms:
    n = Net().to(dev); n.load_state_dict(torch.load(os.path.expanduser(_d))); dets.append(n)
    n = resnet(3); n.load_state_dict(torch.load(os.path.expanduser(_s))); sub_nets.append(n)
    n = resnet(len(LAB)); n.load_state_dict(torch.load(os.path.expanduser(_c))); call_nets.append(n)
print(f"ensemble of {len(_ms)} model sets", flush=True)
def predict_ens(f): return np.mean([predict_file(d, f) for d in dets], 0)
def cnn_ens(nets, I, T): return np.mean([cnn_predict(n, I, T) for n in nets], 0)
g = pd.read_csv(os.path.join(P, "output/frame_detector_v2/val_threshold_grid.csv"))
thr_a = g.sort_values("f1").thr_activity.iloc[-1]; thr_o = g[g.thr_activity == thr_a].sort_values("subtype_acc_matched").thr_onset.iloc[-1]

def file_windows_path(df, path, **kw):
    x, sr = sf.read(path, dtype="float32"); assert sr == 250000, f"{path}: {sr} Hz"
    if x.ndim > 1: x = x[:, 0]
    return windows(x, df.start.values, df.end.values, **kw)

files_in = sorted(f for f in os.listdir(audio_dir) if f.lower().endswith((".wav", ".flac")))
all_calls, all_units = [], []
for f in files_in:
    t0 = time.time(); path = os.path.join(audio_dir, f)
    spec = {f: file_spectrogram(path)}
    p = predict_ens(f)
    u = decode_units(p)
    if len(u) == 0:
        print(f, "no USVs detected", flush=True); continue
    Iu, Tu = file_windows_path(u, path, **SUB_KW); pc = cnn_ens(sub_nets, Iu, Tu)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pa = (pdt / pdt.sum(1, keepdims=True) + pc) / 2
    u["subunit_type"] = np.array(CLASSES)[pa.argmax(1)]
    for j, c in enumerate(CLASSES): u[f"p_{c}"] = pa[:, j]
    c = u.groupby("call").agg(start=("call_start", "first"), end=("call_end", "first"), n_subunits=("start", "size"),
                              sequence=("subunit_type", "-".join)).reset_index()
    c["rule_subtype"] = c.sequence.map(rule)
    Ik, Tk = file_windows_path(c, path, **CALL_KW); pk = cnn_ens(call_nets, Ik, Tk)
    R = np.stack([(c.rule_subtype == l).values for l in LAB], 1).astype(float)
    pf = FUSION_W * pk + (1 - FUSION_W) * R
    c["subtype"] = np.array(LAB)[pf.argmax(1)]; c["subtype_confidence"] = pf.max(1)
    c.insert(0, "sound.files", f); u.insert(0, "sound.files", f)
    all_calls.append(c); all_units.append(u[["sound.files", "call", "start", "end", "subunit_type"] + [f"p_{k}" for k in CLASSES]])
    # Raven selection table (calls)
    rv = pd.DataFrame({"Selection": np.arange(1, len(c) + 1), "View": "Spectrogram 1", "Channel": 1,
                       "Begin Time (s)": c.start.round(5), "End Time (s)": c.end.round(5),
                       "Low Freq (Hz)": 20000, "High Freq (Hz)": 110000, "subtype": c.subtype, "sequence": c.sequence,
                       "confidence": c.subtype_confidence.round(3)})
    rv.to_csv(os.path.join(out_dir, os.path.splitext(f)[0] + ".Table.1.selections.txt"), sep="\t", index=False)
    print(f"{f}: {len(c)} calls, {len(u)} sub-units ({time.time() - t0:.0f} s)", flush=True)

calls = pd.concat(all_calls, ignore_index=True); units = pd.concat(all_units, ignore_index=True)
calls.round(5).to_csv(os.path.join(out_dir, "calls.csv"), index=False)
units.round(5).to_csv(os.path.join(out_dir, "subunits.csv"), index=False)
counts = calls.pivot_table(index="sound.files", columns="subtype", values="start", aggfunc="size", fill_value=0)
counts["total"] = counts.sum(1)
counts = counts.reindex(files_in, fill_value=0)
counts.to_csv(os.path.join(out_dir, "subtype_counts.csv"))
print(counts.to_string())
