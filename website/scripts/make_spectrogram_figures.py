"""Example spectrograms for the website: a few seconds of a test recording with the manual annotations (what the
models learn from) and the detections of the installed counters / classifier. Output: website/figures/*.png"""
import os, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT = os.path.expanduser("~/Dropbox/Projects/rat_vocalization_alcohol"); TD = os.path.expanduser("~/Dropbox/Projects/rat_usv_training_data")
SW = os.path.expanduser("~/Dropbox/Projects/SqueakID")   # detection engine and installed models
sys.path.insert(0, os.path.join(SW, "usvtools/inst/python")); import usvdetect as u
M = os.path.join(SW, "usvtools/dist/modelos_usv"); F = os.path.join(ROOT, "website/figures")
cal = pd.read_csv(os.path.join(TD, "data/processed/calls.csv")); c22 = pd.read_csv(os.path.join(TD, "data/processed/calls_22khz.csv"))
INK, BLUE, ORANGE = "#191919", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": "#666666", "ytick.color": "#666666"})

def spec_window(path, t0, t1):
    d = u.CallDetector(M, device="cpu"); x = u._read(path, t1 + 1)
    s = d.spectrogram(x); a, b = int(u.time_to_frame(t0)), int(u.time_to_frame(t1))
    return s[:, a:b], u._freqs[u.FSEL] / 1000

def draw(ax, S, f, t0, t1, boxes, color, label_col=None, ls="-"):
    ax.imshow(S, aspect="auto", cmap="Greys", extent=[t0, t1, f.min(), f.max()], vmin=0, vmax=230)
    for _, r in boxes.iterrows():
        lo, hi = r.get("bottom.freq", np.nan), r.get("top.freq", np.nan)
        if not np.isfinite(lo): lo, hi = 20, 110
        ax.add_patch(Rectangle((r.start, lo), r.end - r.start, hi - lo, fill=False, ec=color, lw=1.6, ls=ls))
        if label_col and isinstance(r.get(label_col), str): ax.text((r.start + r.end) / 2, hi + 2, r[label_col], color=INK, ha="center", va="bottom", fontsize=8)
    ax.set_xlim(t0, t1); ax.set_ylabel("Frequency (kHz)")

# 1. 50-kHz calls with subtypes: C3188 test recording, dense window
rec, src = "742-B5-A30_0019.flac", "c3188"; path = os.path.join(TD, "data/raw/audio", src, rec)
g = cal[cal["sound.files"] == rec].sort_values("start")
st = g.start.values; best = max(range(len(st)), key=lambda i: ((st >= st[i]) & (st < st[i] + 2.5)).sum()); t0 = max(st[best] - 0.2, 0); t1 = t0 + 2.5
S, f = spec_window(path, t0, t1); w = g[(g.end > t0) & (g.start < t1)]
o = os.path.expanduser("~/perch_work/website_classify_fast"); pr = pd.read_csv(os.path.join(o, "all_calls.csv"))
fcol = [c for c in pr.columns if c in ("archivo", "sound.files")][0]; scol = [c for c in pr.columns if c in ("subtipo", "subtype")][0]
icol = [c for c in pr.columns if c in ("inicio", "start")][0]; ecol = [c for c in pr.columns if c in ("fin", "end")][0]
p = pr[pr[fcol] == rec].rename(columns={icol: "start", ecol: "end", scol: "subtype"}); p = p[(p.end > t0) & (p.start < t1)]
p["bottom.freq"], p["top.freq"] = 25, 105
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
draw(ax[0], S, f, t0, t1, w, BLUE, "subtype"); ax[0].set_title("Manual annotations (what the models learn from)", loc="left", color=INK)
draw(ax[1], S, f, t0, t1, p, ORANGE, "subtype", "--"); ax[1].set_title("Program output (classify 50-kHz calls)", loc="left", color=INK)
ax[1].set_xlabel("Time (s)"); fig.tight_layout(); fig.savefig(os.path.join(F, "example_50khz.png"), dpi=200); plt.close(fig)

# 2. raw spectrogram only (what the model sees)
fig, ax = plt.subplots(figsize=(10, 3)); draw(ax, S, f, t0, t1, w.iloc[:0], BLUE); ax.set_xlabel("Time (s)")
ax.set_title("Spectrogram: time on the x axis, pitch (frequency) on the y axis, loudness as darkness", loc="left", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(F, "spectrogram_only.png"), dpi=200); plt.close(fig)

# 3. 22-kHz calls (recording without bedding)
rec, src = "T0000013.flac", "no_bedding"; path = os.path.join(TD, "data/raw/audio", src, rec)
g = c22[c22["sound.files"] == rec].sort_values("start"); st = g.start.values
best = max(range(len(st)), key=lambda i: ((st >= st[i]) & (st < st[i] + 3)).sum()); t0 = max(st[best] - 0.3, 0); t1 = t0 + 3
S, f = spec_window(path, t0, t1); w = g[(g.end > t0) & (g.start < t1)]
g50 = cal[(cal["sound.files"] == rec) & (cal.end > t0) & (cal.start < t1)]
fig, ax = plt.subplots(figsize=(10, 3.4)); draw(ax, S, f, t0, t1, w, ORANGE); draw(ax, S, f, t0, t1, g50, BLUE)
ax.set_xlabel("Time (s)"); ax.set_title("22-kHz calls: long and low (manual annotations, orange boxes)", loc="left", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(F, "example_22khz.png"), dpi=200); plt.close(fig)
print("ok")
