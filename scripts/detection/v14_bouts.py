"""v14: is the bedding noise made of bouts (rats moving on the substrate) or a steady background? And a bank of movement noise
for training (step 2). Training recordings of the curated set only (no test recordings, none with zero annotated calls).
Impact = frame (1 ms) with at least 15 % of the 15-90 kHz rows > 10 dB over their median. Only frames >= 20 ms from any call.
Per recording, in 100-ms windows of background:
  fano       variance / mean of the impacts per window (1 = steady random clicks; much more than 1 = bouts)
  quiet_pct  share of windows without impacts;  bout_pct  share with >= 10 impacts (rustle)
  top10_pct  share of all impacts that fall in the busiest 10 % of the windows
Noise bank: background stretches of 0.65 s (one detector tile) with no call within 20 ms, all recordings, with their impact count;
step 2 mixes their audio into calls of quiet recordings.
Output: output/v14_noise/bouts_per_recording.csv, bouts_summary.csv, bouts_timeline.png; ~/perch_work/v14/noise_bank.csv"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v14_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.join(P, "output/v14_noise"); W14 = os.path.expanduser("~/perch_work/v14"); os.makedirs(W14, exist_ok=True)
rec = pd.read_csv(f"{CUR}/recordings.csv"); rec = rec[(rec.split == "train") & (rec.n_calls > 0)]
cal = pd.concat([pd.read_csv(f"{CUR}/calls.csv"), pd.read_csv(f"{CUR}/calls_22khz.csv")])
band = (freqs[FSEL][::-1] / 1000) <= 90; WIN = int(round(0.1 / HOP_S)); TILE = TILE_W
rows, bank, tl = [], [], {}
for src, f in zip(rec.source, rec["sound.files"]):
    S = spectrogram(os.path.join(DIRS[src], f))[band]; T = S.shape[1]; imp = (S > 255 / 4).mean(0) >= 0.15
    near = np.zeros(T, bool)
    for s, e in zip(*cal.loc[cal["sound.files"] == f, ["start", "end"]].values.T): near[max(int(time_to_frame(s)) - 20, 0):int(time_to_frame(e)) + 21] = True
    n = T // WIN; ok = ~near[:n * WIN].reshape(n, WIN).any(1); c = imp[:n * WIN].reshape(n, WIN).sum(1)[ok]
    srt = np.sort(c)[::-1]
    rows.append({"group": GROUP[src], "file": f, "impacts_per_s": c.mean() * 10, "fano": c.var() / max(c.mean(), 1e-9), "quiet_pct": 100 * (c == 0).mean(),
                 "bout_pct": 100 * (c >= 10).mean(), "top10_pct": 100 * srt[:max(len(srt) // 10, 1)].sum() / max(srt.sum(), 1)})
    tl.setdefault(GROUP[src], []).append((f, imp[:int(60 / HOP_S)] & ~near[:int(60 / HOP_S)]))
    for a in range(0, T - TILE, TILE):                                           # bank: whole tiles of background
        if not near[a:a + TILE].any(): bank.append((src, f, round(a * HOP_S, 4), round((a + TILE) * HOP_S + NFFT / SR, 4), int(imp[a:a + TILE].sum())))
    r = rows[-1]; print(f"{r['group']:15s} {f:28s} {r['impacts_per_s']:6.1f}/s  fano {r['fano']:6.1f}  quiet {r['quiet_pct']:5.1f}%  bouts {r['bout_pct']:5.1f}%  top10 {r['top10_pct']:5.1f}%", flush=True)
R = pd.DataFrame(rows); R.round(3).to_csv(f"{OUT}/bouts_per_recording.csv", index=False)
Sm = R.groupby("group")[["impacts_per_s", "fano", "quiet_pct", "bout_pct", "top10_pct"]].median().round(2); Sm.insert(0, "recordings", R.groupby("group").size())
Sm.to_csv(f"{OUT}/bouts_summary.csv"); print(Sm.to_string())
B = pd.DataFrame(bank, columns=["source", "file", "start", "end", "impacts"]); B.to_csv(f"{W14}/noise_bank.csv", index=False)
print(B.groupby("source").impacts.describe(percentiles=[.5, .9]).round(1).to_string())
fig, ax = plt.subplots(3, 1, figsize=(12, 5.5), sharex=True)                     # first minute of the median recording of each group
for i, g in enumerate(GROUP.values()):
    v = R[R.group == g].sort_values("impacts_per_s"); f = v.file.iloc[len(v) // 2]; x = dict(tl[g])[f]
    rate = np.convolve(x, np.ones(WIN), "same") * 10; ax[i].plot(np.arange(len(x)) * HOP_S, rate, lw=0.6, color="#555555")
    ax[i].set_title(f"{g}: {f} (median recording)", fontsize=9); ax[i].set_ylabel("impacts/s")
ax[-1].set_xlabel("s (first minute; gaps = near a call)"); fig.tight_layout(); fig.savefig(f"{OUT}/bouts_timeline.png", dpi=110)
