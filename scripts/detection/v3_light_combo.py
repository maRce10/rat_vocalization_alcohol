"""Light call detector (band-pass 30-115 kHz) retrained with C3188 + the curated external data of the old ohun project.
External data (only the curated annotation sets that trained the ohun models):
  no bedding: fixed_pooled_manual_annotations_JE.txt, 12 original 250-kHz recordings (T00000xx.WAV, Google Drive
              "Audios 45 min"); calls = boxes joined when overlapping / < 5 ms apart (old_calls.csv, old_usv_prep.py)
  bedding:    pooled_manual_annotations_with_bedding.txt, the 6 TH recordings found with aligned audio
              (TH-17 excluded: audio does not match its annotations; the other 40 TH recordings were not found)
Splits: no bedding train 8 / test 4 (T04, T10, T12, T13); bedding train 4 (TH-01, 09, 21, 29) / test 2 (TH-13, 25).
Bedding training calls are sampled 3x more often (few calls).
Phase 1: C3188 train + external train -> checkpoint, thresholds and confidence filter chosen on C3188 val.
Phase 2: + C3188 val (fixed 12000 steps). Compared with A (current light_band_trval.pt) and B (light_band_old.pt).
Output: ~/perch_work/v3/light_band_combo_{tr,trval}.pt + light_band_combo_thresholds.json, output/v3_light/test_combo.csv"""
import os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light_band.py")).read()
exec(src[:src.index("# phase 1")])
OLD = os.path.expanduser("~/perch_work/old_usv"); DATA = os.path.expanduser("~/perch_work/usv_data")
RAT = "/home/m/Dropbox/Projects/rat_ultrasonic_vocalizations/data/processed"

def join_calls(df, fcol, s, e):
    rows = []
    for f, g in df.sort_values([fcol, s]).groupby(fcol):
        cur = None
        for a, b in zip(g[s], g[e]):
            if cur and a - cur[1] < 0.005: cur[1] = max(cur[1], b)
            else:
                if cur: rows.append([f, *cur])
                cur = [a, b]
        rows.append([f, *cur])
    return pd.DataFrame(rows, columns=["sound.files", "start", "end"])

# no bedding (original 250-kHz WAV)
nb = pd.read_csv(os.path.join(OLD, "old_calls.csv")); nb["sound.files"] = nb["sound.files"].str.replace(".flac", ".WAV", regex=False)
nb = nb[["sound.files", "start", "end"]]; nb_path = {f: os.path.join(DATA, "no_bedding", f) for f in nb["sound.files"].unique()}
NB_TEST = ["T0000004.WAV", "T0000010.WAV", "T0000012.WAV", "T0000013.WAV"]; NB_TRAIN = sorted(set(nb_path) - set(NB_TEST))
# bedding
pb = pd.read_csv(os.path.join(RAT, "pooled_manual_annotations_with_bedding.txt"), sep="\t")
pb["sound.files"] = pb["Begin File"]; pb["s"] = pb["File Offset (s)"]; pb["e"] = pb.s + pb["End Time (s)"] - pb["Begin Time (s)"]
BED_TRAIN = ["TH-01.wav", "TH-09.wav", "TH-21.wav", "TH-29.wav"]; BED_TEST = ["TH-13.wav", "TH-25.wav"]
bd = join_calls(pb[pb["sound.files"].isin(BED_TRAIN + BED_TEST)], "sound.files", "s", "e")
bd_path = {f: glob.glob(os.path.join(DATA, "bedding", f.replace(".wav", "") + " *.wav"))[0] for f in BED_TRAIN + BED_TEST}
ext = pd.concat([nb, bd], ignore_index=True); paths = {**nb_path, **bd_path}
print("external calls:", ext.groupby("sound.files").size().to_dict(), flush=True)
for f, pth in paths.items():
    s = file_spectrogram_long(pth); s[OUT_ROWS] = 0; spec[f] = s
    T = s.shape[1]; y = np.zeros((3, T), np.uint8); g = ext[ext["sound.files"] == f]
    for a, b in zip(g.start, g.end):
        f0 = int(np.clip(np.round(time_to_frame(a)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(b)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1, max(f0 - 1, 0):f0 + 2] = 1; y[2, max(f1 - 2, 0):f1 + 1] = 1
    ctarg[f] = y
EXT_TRAIN = NB_TRAIN + BED_TRAIN
btr = ext[ext["sound.files"].isin(BED_TRAIN)]
calls_all_f = pd.concat([calls_all_f, ext[ext["sound.files"].isin(NB_TRAIN)], btr, btr, btr], ignore_index=True)
print("external recordings ready", flush=True)
_gt = gt_calls
def gt_calls(fl):
    o = [f for f in fl if f in paths]
    return pd.concat([_gt([f for f in fl if f not in o]), ext[ext["sound.files"].isin(o)]], ignore_index=True)

# phase 1: thresholds on C3188 val
p1 = os.path.join(V3, "light_band_combo_tr.pt")
if os.path.exists(p1): net1 = LightNet().to(dev); net1.load_state_dict(torch.load(p1))
else: net1 = train(files["train"] + EXT_TRAIN, STEPS, 5, True); torch.save(net1.state_dict(), p1)
vp = {f: probs(net1, f) for f in files["val"]}
G = pd.DataFrame([ev_calls(vp, files["val"], a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.5, 0.7, 0.9, 1.01]])
b = G.sort_values("f1").iloc[-1]; ta, to = float(b.thr_activity), float(b.thr_onset)
dv = dets(net1, files["val"], ta, to)
cg = pd.DataFrame([{"conf": c, **score(dv[dv.p_mean >= c].reset_index(drop=True), files["val"])[0]} for c in np.round(np.arange(0.5, 0.91, 0.05), 2)])
conf = float(cg.sort_values("f1").conf.iloc[-1]); print("val thresholds:", ta, to, "confidence:", conf, flush=True)
json.dump({"thr_activity": ta, "thr_onset": to, "conf": conf, "band_khz": BAND}, open(os.path.join(V3, "light_band_combo_thresholds.json"), "w"))
# phase 2
p2 = os.path.join(V3, "light_band_combo_trval.pt")
if os.path.exists(p2): net2 = LightNet().to(dev); net2.load_state_dict(torch.load(p2))
else: net2 = train(files["train"] + files["val"] + EXT_TRAIN, 12000, 7, False); torch.save(net2.state_dict(), p2)

thA = json.load(open(os.path.join(V3, "light_band_thresholds.json")))
models = [("A: C3188 only (current)", "light_band_trval.pt", thA), ("B: C3188 + old no-bedding", "light_band_old.pt", thA),
          ("C: C3188 + no-bedding + bedding", None, {"thr_activity": ta, "thr_onset": to, "conf": conf})]
res, counts = {}, {}
for name, pt, th in models:
    if pt: n_ = LightNet().to(dev); n_.load_state_dict(torch.load(os.path.join(V3, pt)))
    else: n_ = net2
    for tset, fl in [("C3188 test", files["test"]), ("no-bedding test", NB_TEST), ("bedding test", BED_TEST)]:
        d = dets(n_, fl, th["thr_activity"], th["thr_onset"]); d = d[d.p_mean >= th["conf"]].reset_index(drop=True)
        r, cnt = score(d, fl); res[f"{name} | {tset}"] = r
        if tset != "C3188 test": counts[name] = pd.concat([counts.get(name, pd.Series(dtype=int)), cnt["pred"].astype(int)])
R = pd.DataFrame(res).T; R.round(4).to_csv(os.path.join(OUTD, "test_combo.csv"))
C = pd.DataFrame(counts); C.insert(0, "manual", gt_calls(NB_TEST + BED_TEST).groupby("sound.files").size().reindex(C.index).astype(int))
C.to_csv(os.path.join(OUTD, "test_combo_counts.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string()); print(C.to_string())
