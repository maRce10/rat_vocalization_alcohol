"""Light call detector (band-pass 30-115 kHz) retrained with the curated training data set
(Projects/rat_usv_training_data: C3188 + old ohun no-bedding + bedding recordings; see its README).
C3188 keeps its train / val / test sessions; external recordings use the split in recordings.csv
(no bedding: train 8 / test 4; bedding: train 32 / test 11). Bedding training calls are sampled 3x more often.
Phase 1: C3188 train + external train -> checkpoint, thresholds and confidence filter chosen on C3188 val.
Phase 2: + C3188 val (fixed 12000 steps). Compared with A (current light_band_trval.pt) and B (light_band_old.pt).
Output: ~/perch_work/v3/light_band_cur_{tr,trval}.pt + light_band_cur_thresholds.json, output/v3_light/test_curated.csv"""
import os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light_band.py")).read()
exec(src[:src.index("# phase 1")])
CUR = "/home/m/Dropbox/Projects/rat_usv_training_data"
rec = pd.read_csv(os.path.join(CUR, "data/processed/recordings.csv")); cal = pd.read_csv(os.path.join(CUR, "data/processed/calls.csv"))
xr = rec[rec.source != "c3188"]
paths = {f: os.path.join(CUR, "data/raw/audio", s_, f) for s_, f in zip(xr.source, xr["sound.files"])}
ext = cal[cal["sound.files"].isin(paths)][["sound.files", "start", "end"]].reset_index(drop=True)
NB_TRAIN = xr["sound.files"][(xr.source == "no_bedding") & (xr.split == "train")].tolist(); NB_TEST = xr["sound.files"][(xr.source == "no_bedding") & (xr.split == "test")].tolist()
BED_TRAIN = xr["sound.files"][(xr.source == "bedding") & (xr.split == "train")].tolist(); BED_TEST = xr["sound.files"][(xr.source == "bedding") & (xr.split == "test")].tolist()
print("external:", len(NB_TRAIN), len(NB_TEST), len(BED_TRAIN), len(BED_TEST), "calls", len(ext), flush=True)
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
p1 = os.path.join(V3, "light_band_cur_tr.pt")
if os.path.exists(p1): net1 = LightNet().to(dev); net1.load_state_dict(torch.load(p1))
else: net1 = train(files["train"] + EXT_TRAIN, STEPS, 5, True); torch.save(net1.state_dict(), p1)
vp = {f: probs(net1, f) for f in files["val"]}
G = pd.DataFrame([ev_calls(vp, files["val"], a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.5, 0.7, 0.9, 1.01]])
b = G.sort_values("f1").iloc[-1]; ta, to = float(b.thr_activity), float(b.thr_onset)
dv = dets(net1, files["val"], ta, to)
cg = pd.DataFrame([{"conf": c, **score(dv[dv.p_mean >= c].reset_index(drop=True), files["val"])[0]} for c in np.round(np.arange(0.5, 0.91, 0.05), 2)])
conf = float(cg.sort_values("f1").conf.iloc[-1]); print("val thresholds:", ta, to, "confidence:", conf, flush=True)
json.dump({"thr_activity": ta, "thr_onset": to, "conf": conf, "band_khz": BAND}, open(os.path.join(V3, "light_band_cur_thresholds.json"), "w"))
# phase 2
p2 = os.path.join(V3, "light_band_cur_trval.pt")
if os.path.exists(p2): net2 = LightNet().to(dev); net2.load_state_dict(torch.load(p2))
else: net2 = train(files["train"] + files["val"] + EXT_TRAIN, 12000, 7, False); torch.save(net2.state_dict(), p2)

thA = json.load(open(os.path.join(V3, "light_band_thresholds.json")))
models = [("A: C3188 only (current)", "light_band_trval.pt", thA), ("B: C3188 + old no-bedding", "light_band_old.pt", thA),
          ("C: curated set (C3188 + no-bedding + 43 bedding)", None, {"thr_activity": ta, "thr_onset": to, "conf": conf})]
res, counts = {}, {}
for name, pt, th in models:
    if pt: n_ = LightNet().to(dev); n_.load_state_dict(torch.load(os.path.join(V3, pt)))
    else: n_ = net2
    for tset, fl in [("C3188 test", files["test"]), ("no-bedding test", NB_TEST), ("bedding test", BED_TEST)]:
        d = dets(n_, fl, th["thr_activity"], th["thr_onset"]); d = d[d.p_mean >= th["conf"]].reset_index(drop=True)
        r, cnt = score(d, fl); res[f"{name} | {tset}"] = r
        if tset != "C3188 test": counts[name] = pd.concat([counts.get(name, pd.Series(dtype=int)), cnt["pred"].astype(int)])
R = pd.DataFrame(res).T; R.round(4).to_csv(os.path.join(OUTD, "test_curated.csv"))
C = pd.DataFrame(counts); C.insert(0, "manual", gt_calls(NB_TEST + BED_TEST).groupby("sound.files").size().reindex(C.index).astype(int))
C.to_csv(os.path.join(OUTD, "test_curated_counts.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string()); print(C.to_string())
