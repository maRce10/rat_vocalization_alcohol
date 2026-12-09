"""Prepare the external no-bedding data set (old ohun project, open-field recordings T0000001-T0000015).

Audio: figshare article 12988730 (85-s clips at 185 kHz) -> clips concatenated per recording and resampled to
250 kHz (FLAC) in ~/perch_work/old_usv/recs/. Only the 12 recordings with manual annotations are used.
Annotations: rat_ultrasonic_vocalizations/data/processed/fixed_pooled_manual_annotations_JE.txt (Raven, whole
calls; start = File Offset). Boxes overlapping or < 5 ms apart are joined (same rule as the C3188 data).
Check: in-box vs shifted-box spectrogram energy (alignment of annotations and reconstructed audio).
Output: ~/perch_work/old_usv/old_calls.csv (sound.files, start, end, bottom.freq, top.freq)
"""
import os, sys, glob, re, numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from det_common import *
OLD = os.path.expanduser("~/perch_work/old_usv"); RECS = os.path.join(OLD, "recs"); os.makedirs(RECS, exist_ok=True)
ANN = "/home/m/Dropbox/Projects/rat_ultrasonic_vocalizations/data/processed/fixed_pooled_manual_annotations_JE.txt"

a = pd.read_csv(ANN, sep="\t")
a["rec"] = a["Begin File"].str.replace(".WAV", "", regex=False)
a["start"] = a["File Offset (s)"]; a["end"] = a.start + (a["End Time (s)"] - a["Begin Time (s)"])
a["bottom.freq"] = a["Low Freq (Hz)"] / 1000; a["top.freq"] = a["High Freq (Hz)"] / 1000
rows = []
for rec, g in a.sort_values(["rec", "start"]).groupby("rec"):
    cur = None
    for s, e, lo, hi in zip(g.start, g.end, g["bottom.freq"], g["top.freq"]):
        if cur and s - cur[1] < 0.005: cur = [cur[0], max(cur[1], e), min(cur[2], lo), max(cur[3], hi)]
        else:
            if cur: rows.append([rec + ".flac", *cur])
            cur = [s, e, lo, hi]
    rows.append([rec + ".flac", *cur])
calls = pd.DataFrame(rows, columns=["sound.files", "start", "end", "bottom.freq", "top.freq"])
print(f"{len(a)} boxes -> {len(calls)} calls after joining overlaps / gaps < 5 ms")

for rec in sorted(a.rec.unique()):
    out = os.path.join(RECS, rec + ".flac")
    if os.path.exists(out): continue
    clips = sorted(glob.glob(os.path.join(OLD, "figshare_clips", rec + "-*.wav")), key=lambda f: int(re.search(r"-(\d+)\.wav$", f)[1]))
    x = np.concatenate([sf.read(f, dtype="float32")[0] for f in clips])
    y = resample_poly(x, 50, 37).astype(np.float32)  # 185 kHz -> 250 kHz
    sf.write(out, np.clip(y, -1, 1), SR, subtype="PCM_16"); print(rec, f"{len(x) / 185000 / 60:.1f} min", flush=True)

# alignment check: mean energy (35-90 kHz rows) inside boxes vs the same boxes shifted by +-0.5 s
chk = []
for f, g in calls.groupby("sound.files"):
    S = file_spectrogram_long(os.path.join(RECS, f)).astype(np.float32); T = S.shape[1]
    r0, r1 = int(freq_to_row(90)), int(freq_to_row(35))
    def en(sh):
        v = []
        for s, e in zip(g.start + sh, g.end + sh):
            k0, k1 = int(time_to_frame(s)), int(time_to_frame(e)) + 1
            if 0 <= k0 and k1 < T: v.append(S[r0:r1, k0:k1].max(0).mean())
        return np.mean(v) if v else np.nan
    chk.append({"rec": f, "n_calls": len(g), "minutes": T * HOP_S / 60, "in_box": en(0), "shift_-0.5s": en(-0.5), "shift_+0.5s": en(0.5),
                "dur_ms_median": (g.end - g.start).median() * 1000})
C = pd.DataFrame(chk); print(C.round(1).to_string())
calls.to_csv(os.path.join(OLD, "old_calls.csv"), index=False); C.to_csv(os.path.join(OLD, "alignment_check.csv"), index=False)
