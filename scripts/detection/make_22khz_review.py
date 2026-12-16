"""Review page for 22-kHz calls in bedding set 1 (its annotators marked only 50-kHz calls).
1. Candidates: the 22-kHz counter of SqueakID 0.8.0 with a permissive threshold (activity > 0.15, no confidence filter, no
   false-positive filter) on every annotated set-1 recording (training and test; the recordings with no annotations are left
   out). Each candidate gets a spectrogram (10-60 kHz, 1 s of context on each side) and its sound slowed down 10 times.
2. Overview of each recording: the 15-40 kHz band, 60 s per strip (about 50 ms per pixel), candidates boxed. Clicking a spot
   marks a call the counter missed.
Answers stay in the browser (localStorage) and are downloaded as a CSV. Local use only.
Output: output/review_22khz/index.html (+ img/, audio/), candidates.csv"""
import os, sys, json, numpy as np, pandas as pd, soundfile as sf
from scipy.signal import butter, sosfiltfilt
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/m/Dropbox/software/SqueakID/usvtools/inst/python"); import usvdetect as U
P = "/home/m/Dropbox/Projects/rat_vocalization_alcohol"; CUR = "/home/m/Dropbox/Projects/rat_usv_training_data/data/processed"
AUD = "/home/m/perch_work/usv_data/c3188"; MODELS = "/home/m/Dropbox/software/SqueakID/usvtools/dist/modelos_usv"
O = os.path.join(P, "output/review_22khz"); [os.makedirs(os.path.join(O, d), exist_ok=True) for d in ("img", "audio")]
SR, SLOW, STRIP_S, PX_FR = 250000, 10, 60, 50
rec = pd.read_csv(f"{CUR}/recordings.csv"); rec = rec[(rec.source == "c3188") & (rec.n_calls > 0)].sort_values("sound.files").reset_index(drop=True)
det = U.CallDetector(MODELS, "cuda", call_type="22", bedding=True); det.thr_a, det.conf, det.verifier = 0.15, 0.0, None
rf = det.rf_khz; band = (rf >= 15) & (rf <= 40); show = (rf >= 10) & (rf <= 60)
sos = butter(6, [15000, 40000], "bandpass", fs=SR, output="sos"); fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=100)
C, recs = [], []
for _, r in rec.iterrows():
    f = r["sound.files"]; x = U._read(os.path.join(AUD, f)); s = det.spectrogram(x); s0 = s.copy(); s[det.out_rows] = 0
    p = det.call_probs(s); c = det.decode_calls(p)
    if len(c):
        a = np.clip(np.round(U.time_to_frame(c.start)).astype(int), 0, p.shape[1] - 1); b = np.clip(np.round(U.time_to_frame(c.end)).astype(int), a + 1, p.shape[1])
        c["p_mean"] = [p[0, i:j].mean() for i, j in zip(a, b)]; c["p_max"] = [p[0, i:j].max() for i, j in zip(a, b)]; c["dur_ms"] = (c.end - c.start) * 1000
        c = c[c.dur_ms >= 20].reset_index(drop=True)
    for _, q in c.iterrows():
        i = len(C) + 1; t0, t1 = max(q.start - 1, 0), min(q.end + 1, len(x) / SR); a, b = int(U.time_to_frame(t0)), int(U.time_to_frame(t1))
        ax.clear(); ax.imshow(s0[show][:, a:b], aspect="auto", cmap="gray_r", vmin=0, vmax=255, extent=[t0, t1, rf[show].min(), rf[show].max()])
        for v in (q.start, q.end): ax.axvline(v, color="#2a78d6", lw=1, ls="--")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("kHz"); fig.tight_layout(); fig.savefig(f"{O}/img/c{i}.jpg", pil_kwargs=dict(quality=75))
        y = sosfiltfilt(sos, x[int(max(q.start - 0.3, 0) * SR):int(min(q.end + 0.3, len(x) / SR) * SR)])[::3]; y = 0.9 * y / (np.abs(y).max() + 1e-9)
        sf.write(f"{O}/audio/c{i}.wav", y, SR // 3 // SLOW, subtype="PCM_16")
        C.append(dict(id=i, file=f, split=r.split, start=round(q.start, 3), end=round(q.end, 3), dur_ms=round(q.dur_ms), p_mean=round(float(q.p_mean), 3), p_max=round(float(q.p_max), 3)))
    # overview: 15-40 kHz, strips of 60 s, max over 50 frames per pixel
    B = s0[band]; T = B.shape[1] // PX_FR * PX_FR; ov = B[:, :T].reshape(B.shape[0], -1, PX_FR).max(2); w = int(round(STRIP_S / (PX_FR * U.HOP_S)))
    n = -(-ov.shape[1] // w); ov = np.pad(ov, ((0, 0), (0, n * w - ov.shape[1]))); img = np.concatenate([np.pad(ov[:, k * w:(k + 1) * w], ((0, 6), (0, 0)), constant_values=40) for k in range(n)], 0)
    plt.imsave(f"{O}/img/{f[:-5]}_overview.png", 255 - img, cmap="gray", vmin=0, vmax=255)
    recs.append(dict(file=f, split=r.split, minutes=round(len(x) / SR / 60, 1), strips=n, strip_px=w, strip_h=int(B.shape[0]) + 6, s_per_px=PX_FR * U.HOP_S, n_cand=int(len(c))))
    print(f"{f}: {len(c)} candidates", flush=True)
pd.DataFrame(C).to_csv(f"{O}/candidates.csv", index=False); json.dump({"recs": recs, "cands": C}, open(f"{O}/data.json", "w"))
print(f"{len(rec)} recordings, {len(C)} candidates", flush=True)
