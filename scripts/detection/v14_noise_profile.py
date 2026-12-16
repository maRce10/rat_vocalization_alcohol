"""v14, step 1 of the denoising plan: what the background noise looks like with and without bedding.
Training recordings of the curated set (Projects/rat_usv_training_data; recordings with no annotated calls are left out; test
recordings are not read). Spectrogram as SqueakID (det_common.file_spectrogram: dB minus the median of each frequency row,
0-40 dB). Only frames at least 20 ms from any annotated call (50 or 22 kHz) count as noise.
Band 15-90 kHz for every comparison: the recordings without bedding were made at 185 kHz, so they have nothing above 92.5 kHz.
Per recording: share of noise frames that are
  - active      at least 2 % of the rows > 10 dB over their median (something is there)
  - broadband   at least 30 % of the rows > 10 dB (rustle / click spread over the band)
plus the length of broadband events, the level of each band in active frames, and how many calls overlap a broadband frame.
Output: output/v14_noise/noise_per_recording.csv, noise_summary.csv, noise_examples.png"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v14_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.join(P, "output/v14_noise"); os.makedirs(OUT, exist_ok=True)
rec = pd.read_csv(f"{CUR}/recordings.csv"); rec = rec[(rec.split == "train") & (rec.n_calls > 0)]
cal = pd.concat([pd.read_csv(f"{CUR}/calls.csv"), pd.read_csv(f"{CUR}/calls_22khz.csv")])
f_rows = freqs[FSEL][::-1] / 1000; band = f_rows <= 90                      # rows of the image, high frequencies on top
bands = {"15-30 kHz": (f_rows >= 15) & (f_rows < 30), "30-60 kHz": (f_rows >= 30) & (f_rows < 60), "60-90 kHz": (f_rows >= 60) & (f_rows <= 90)}
rows, ex = [], {g: [] for g in GROUP.values()}; rng = np.random.default_rng(1)
for src, f in zip(rec.source, rec["sound.files"]):
    S = spectrogram(os.path.join(DIRS[src], f))[band].astype(np.float32) * 40 / 255; T = S.shape[1]
    c = cal[cal["sound.files"] == f]; call = np.zeros(T, bool); near = np.zeros(T, bool)
    for s, e in zip(c.start, c.end):
        a, b = int(time_to_frame(s)), int(time_to_frame(e)) + 1; call[max(a, 0):b] = True; near[max(a - 20, 0):b + 20] = True
    occ = (S > 10).mean(0); noise = ~near; bb = (occ >= 0.30); act = (occ >= 0.02)
    d = np.diff(np.r_[0, (bb & noise).astype(np.int8), 0]); ln = (np.where(d == -1)[0] - np.where(d == 1)[0]) * HOP_S * 1000
    cl = [bb[max(int(time_to_frame(s)), 0):int(time_to_frame(e)) + 1].any() for s, e in zip(c.start, c.end)]
    r = {"group": GROUP[src], "file": f, "minutes": T * HOP_S / 60, "noise_active_pct": 100 * act[noise].mean(), "noise_broadband_pct": 100 * bb[noise].mean(),
         "broadband_events_per_min": len(ln) / (noise.sum() * HOP_S / 60), "broadband_event_ms_median": np.median(ln) if len(ln) else np.nan,
         "calls_touching_broadband_pct": 100 * np.mean(cl)}
    for k, m in bands.items(): r[f"level_{k}_dB"] = S[np.ix_(band_rows := m[band], act & noise)].mean() if (act & noise).any() else np.nan
    rows.append(r); print(f"{GROUP[src]:15s} {f:28s} active {r['noise_active_pct']:5.1f}%  broadband {r['noise_broadband_pct']:5.2f}%  calls on broadband {r['calls_touching_broadband_pct']:5.1f}%", flush=True)
    # examples: 0.6-s noise stretches with the most broadband frames (the worst background of the recording)
    w = 586; ok = np.convolve(noise, np.ones(w), "valid") == w
    if ok.any():
        sc = np.where(ok, np.convolve(bb, np.ones(w), "valid"), -1); i = int(sc.argmax()); ex[GROUP[src]].append((sc[i], f, S[:, i:i + w]))
R = pd.DataFrame(rows); R.round(3).to_csv(f"{OUT}/noise_per_recording.csv", index=False)
num = [c for c in R.columns if c not in ("group", "file")]
Sm = R.groupby("group")[num].median().round(2); Sm.insert(0, "recordings", R.groupby("group").size()); Sm.to_csv(f"{OUT}/noise_summary.csv"); print(Sm.T.to_string())
fig, ax = plt.subplots(3, 3, figsize=(12, 7.5), sharey=True)
for i, g in enumerate(GROUP.values()):
    e = sorted(ex[g], key=lambda t: t[0]); pick = [e[len(e) // 2], e[int(len(e) * 0.8)], e[-1]] if len(e) >= 3 else e
    for j, (sc, f, s) in enumerate(pick):
        a = ax[i, j]; a.imshow(s, aspect="auto", cmap="Greys", vmin=0, vmax=40, extent=[0, s.shape[1] * HOP_S * 1000, 15, 90])
        a.set_title(f"{g}: {f}", fontsize=8); a.set_xlabel("ms" if i == 2 else ""); a.set_ylabel("kHz" if j == 0 else "")
fig.suptitle("Worst 0.6 s of background (no calls) in a typical, a noisy and the noisiest recording of each group"); fig.tight_layout(); fig.savefig(f"{OUT}/noise_examples.png", dpi=110)
