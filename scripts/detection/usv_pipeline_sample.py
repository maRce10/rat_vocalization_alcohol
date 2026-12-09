"""Automatic detection + subtype classification of 50-kHz USVs in new recordings (best pipeline).

  1. frame_detector_v2 (CNN + GRU on the 250 kHz spectrogram): finds sub-units, joins them into calls
     (5-ms rule) and splits calls into sub-units (onset peaks)
  2. sub-unit CNN (time-mask ResNet18) + detector class probabilities (average) -> flat / trill / complex
  3. call CNN (ResNet18 on the whole call) fused with the sub-unit sequence rule (w = 0.7) -> 8 subtypes
Models trained on the 2019 alcohol self-administration recordings (detection_split.csv, train sessions).
Recordings must be 250 kHz (wav or flac).

Outputs in <out_dir>: calls.csv, subunits.csv, subtype_counts.csv and one Raven selection table per
recording (calls; the subtype is in the 'subtype' column).

Batch version: searches <audio_dir> recursively, copies each file to local disk before processing,
appends results per file (resumable) and writes ONE combined Raven selection table for all files
(Begin Time is cumulative over files in sorted order, as Raven does for a file list; Begin Path and
File Offset (s) give the position within each file).

Sample version: processes the files of <plan.csv> (column 'path', relative to <audio_dir>) in order,
analysing only the first MAXSEC seconds of each, and stops when the time budget (BUDGET s) is used.

Usage: python usv_pipeline_sample.py <audio_dir> <out_dir> <plan.csv> [MAXSEC=300] [BUDGET=1140]
"""
import sys, os, time, glob, shutil, tempfile
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision, soundfile as sf
from scipy.signal import stft
from scipy.ndimage import zoom

HERE = os.path.dirname(os.path.abspath(__file__))
T_START = time.time()
audio_dir, out_dir, plan = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out_dir, exist_ok=True)
MAXSEC = float(sys.argv[4]) if len(sys.argv) > 4 else 300; BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 1140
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

files_in = pd.read_csv(plan).path.tolist()
print(len(files_in), "files", flush=True)
done_path = os.path.join(out_dir, "files_done.csv")
done = pd.read_csv(done_path) if os.path.exists(done_path) else pd.DataFrame(columns=["file", "duration", "n_calls"])
tmpdir = tempfile.mkdtemp(dir=os.path.expanduser("~/perch_work"))
calls_path, units_path = os.path.join(out_dir, "calls.csv"), os.path.join(out_dir, "subunits.csv")
for i, f in enumerate(files_in):
    if f in set(done.file): continue
    if time.time() - T_START > BUDGET: print("time budget reached", flush=True); break
    t0 = time.time()
    try:
        path = os.path.join(tmpdir, "x.wav")
        with sf.SoundFile(os.path.join(audio_dir, f)) as src:
            sr0 = src.samplerate; x = src.read(int(MAXSEC * sr0), dtype="int16")
        sf.write(path, x, sr0, subtype="PCM_16")
        dur = sf.info(path).duration
        spec = {f: file_spectrogram(path)}
        p = predict_ens(f)
        u = decode_units(p)
        if len(u):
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
            c.round(5).to_csv(calls_path, mode="a", header=not os.path.exists(calls_path), index=False)
            u[["sound.files", "call", "start", "end", "subunit_type"] + [f"p_{k}" for k in CLASSES]].round(5).to_csv(
                units_path, mode="a", header=not os.path.exists(units_path), index=False)
        done = pd.concat([done, pd.DataFrame([{"file": f, "duration": dur, "n_calls": len(c) if len(u) else 0}])])
    except Exception as e:
        print(f"ERROR {f}: {e}", flush=True); continue
    done.to_csv(done_path, index=False)
    print(f"[{i + 1}/{len(files_in)}] {f}: {done.n_calls.iloc[-1]} calls ({time.time() - t0:.0f} s)", flush=True)
shutil.rmtree(tmpdir, ignore_errors=True)

# combined Raven selection table
done = done.set_index("file").reindex([f for f in files_in if f in set(done.file)]).dropna(subset=["duration"])
offset = done.duration.cumsum() - done.duration
calls = pd.read_csv(calls_path)
calls = calls[calls["sound.files"].isin(done.index)]
calls["ord"] = calls["sound.files"].map({f: k for k, f in enumerate(done.index)})
calls = calls.sort_values(["ord", "start"]).reset_index(drop=True)
off = calls["sound.files"].map(offset)
rv = pd.DataFrame({"Selection": np.arange(1, len(calls) + 1), "View": "Spectrogram 1", "Channel": 1,
                   "Begin Time (s)": (calls.start + off).round(5), "End Time (s)": (calls.end + off).round(5),
                   "Low Freq (Hz)": 20000, "High Freq (Hz)": 110000,
                   "Begin Path": [os.path.join(audio_dir, f) for f in calls["sound.files"]],
                   "File Offset (s)": calls.start.round(5), "Begin File": [os.path.basename(f) for f in calls["sound.files"]],
                   "folder": [os.path.dirname(f) for f in calls["sound.files"]],
                   "subtype": calls.subtype, "sequence": calls.sequence, "n_subunits": calls.n_subunits,
                   "confidence": calls.subtype_confidence.round(3)})
meta = pd.read_csv(plan).set_index("path")
for k in ["cohort", "day", "test", "drug", "box"]:
    if k in meta: rv.insert(rv.columns.get_loc("folder"), k, calls["sound.files"].map(meta[k]).values)
rv.to_csv(os.path.join(out_dir, "all_files.Table.1.selections.txt"), sep="\t", index=False)
counts = calls.pivot_table(index="sound.files", columns="subtype", values="start", aggfunc="size", fill_value=0)
counts = counts.reindex(done.index, fill_value=0); counts["total"] = counts.sum(1)
counts.to_csv(os.path.join(out_dir, "subtype_counts.csv"))
print(len(rv), "calls in", len(done), "files")
