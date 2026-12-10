"""Call counters (light detector, whole calls) for 50-kHz and 22-kHz USVs, trained on the curated data set
(Projects/rat_usv_training_data; 22-kHz calls of the old recordings separated with the ohun rule: mean peak frequency
inside the box 20-30 kHz -> calls_22khz.csv; the rest -> calls.csv). Each counter is trained with and without a
band-pass of the input spectrogram (rows outside the band set to 0) to compare.

  TYPE=50 BAND=band : 30-115 kHz (as the installed detector C)    TYPE=50 BAND=full : 15-120 kHz (whole spectrogram)
  TYPE=22 BAND=band : 15-35 kHz                                    TYPE=22 BAND=full : 15-120 kHz

50 kHz: C3188 train + old train recordings (bedding calls sampled 3x); checkpoint, thresholds and confidence filter on
        C3188 val; phase 2 adds C3188 val (12000 steps). Test: C3188 test, old no-bedding test, old bedding test.
22 kHz: only the old recordings (C3188 annotators did not annotate 22-kHz calls). Phase 1 trains on the old train
        recordings except VAL22 (checkpoint / thresholds on VAL22); phase 2 on all old train recordings.
        Test: old no-bedding + bedding test recordings; detections in C3188 test recordings are counted (no annotations).
Model, decoding and evaluation (temporal IoU >= 0.5) as v3_light.py / v3_light_band.py.
Output: ~/perch_work/v4/count{TYPE}_{BAND}_{tr,trval}.pt + _thresholds.json; output/v4_count/test_{TYPE}_{BAND}.csv
"""
import os, sys
TYPE, BANDV = os.environ.get("TYPE", "50"), os.environ.get("BAND", "band")
BAND_KHZ = {("50", "band"): (30.0, 115.0), ("22", "band"): (15.0, 35.0)}.get((TYPE, BANDV), (0.0, 1000.0))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light_band.py")).read()
src = src[:src.index("# phase 1")].replace("BAND = (30.0, 115.0)", f"BAND = {BAND_KHZ}")
exec(src)
V4 = os.path.expanduser("~/perch_work/v4"); os.makedirs(V4, exist_ok=True)
OUTD = os.path.join(P, "output/v4_count"); os.makedirs(OUTD, exist_ok=True)
TAG = f"count{TYPE}_{BANDV}"
CUR = "/home/m/Dropbox/Projects/rat_usv_training_data"
rec = pd.read_csv(os.path.join(CUR, "data/processed/recordings.csv"))
cal = pd.read_csv(os.path.join(CUR, "data/processed/calls.csv" if TYPE == "50" else "data/processed/calls_22khz.csv"))
xr = rec[rec.source != "c3188"]
paths = {f: os.path.join(CUR, "data/raw/audio", s_, f) for s_, f in zip(xr.source, xr["sound.files"])}
ext = cal[cal["sound.files"].isin(paths)][["sound.files", "start", "end"]].reset_index(drop=True)
sel = lambda src_, sp: xr["sound.files"][(xr.source == src_) & (xr.split == sp)].tolist()
NB_TRAIN, NB_TEST, BED_TRAIN, BED_TEST = sel("no_bedding", "train"), sel("no_bedding", "test"), sel("bedding", "train"), sel("bedding", "test")
for f, pth in paths.items():
    s = file_spectrogram_long(pth); s[OUT_ROWS] = 0; spec[f] = s
    T = s.shape[1]; y = np.zeros((3, T), np.uint8); g = ext[ext["sound.files"] == f]
    for a, b in zip(g.start, g.end):
        f0 = int(np.clip(np.round(time_to_frame(a)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(b)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1, max(f0 - 1, 0):f0 + 2] = 1; y[2, max(f1 - 2, 0):f1 + 1] = 1
    ctarg[f] = y
print(TAG, "band", BAND_KHZ, "| old recordings:", len(paths), "calls", len(ext), flush=True)
EXT_TRAIN = NB_TRAIN + BED_TRAIN
btr = ext[ext["sound.files"].isin(BED_TRAIN)]
_gt = gt_calls
if TYPE == "50":
    calls_all_f = pd.concat([calls_all_f, ext[ext["sound.files"].isin(NB_TRAIN)], btr, btr, btr], ignore_index=True)
    def gt_calls(fl):
        o = [f for f in fl if f in paths]
        return pd.concat([_gt([f for f in fl if f not in o]), ext[ext["sound.files"].isin(o)]], ignore_index=True)
    TR1, VAL, TR2, STEPS1, STEPS2 = files["train"] + EXT_TRAIN, files["val"], files["train"] + files["val"] + EXT_TRAIN, STEPS, 12000
else:
    VAL22 = ["T0000015.flac", "TH-09.flac", "TH-40.flac", "TH-02.flac", "TH-08.flac"]
    calls_all_f = pd.concat([ext[ext["sound.files"].isin(NB_TRAIN)], btr, btr, btr], ignore_index=True)
    def gt_calls(fl):
        return ext[ext["sound.files"].isin(fl)]
    TR1, VAL, TR2, STEPS1, STEPS2 = [f for f in EXT_TRAIN if f not in VAL22], VAL22, EXT_TRAIN, 6000, 6000
    files["val"] = VAL22                                   # used by train() to pick the checkpoint
TESTS = ([("C3188 test", files["test"])] if TYPE == "50" else []) + [("no-bedding test", NB_TEST), ("bedding test", BED_TEST)]

# phase 1: checkpoint, thresholds and confidence filter on VAL
p1 = os.path.join(V4, TAG + "_tr.pt")
if os.path.exists(p1): net1 = LightNet().to(dev); net1.load_state_dict(torch.load(p1))
else: net1 = train(TR1, STEPS1, 5, True); torch.save(net1.state_dict(), p1)
vp = {f: probs(net1, f) for f in VAL}
G = pd.DataFrame([ev_calls(vp, VAL, a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.5, 0.7, 0.9, 1.01]])
b = G.sort_values("f1").iloc[-1]; ta, to = float(b.thr_activity), float(b.thr_onset)
dv = dets(net1, VAL, ta, to)
cg = pd.DataFrame([{"conf": c, **score(dv[dv.p_mean >= c].reset_index(drop=True), VAL)[0]} for c in np.round(np.arange(0.5, 0.91, 0.05), 2)])
conf = float(cg.sort_values("f1").conf.iloc[-1]); print("val thresholds:", ta, to, "confidence:", conf, flush=True)
TH = {"thr_activity": ta, "thr_onset": to, "conf": conf, "band_khz": list(BAND_KHZ) if BANDV == "band" else None, "call_type": f"{TYPE}kHz"}
json.dump(TH, open(os.path.join(V4, TAG + "_thresholds.json"), "w"))
# phase 2
p2 = os.path.join(V4, TAG + "_trval.pt")
if os.path.exists(p2): net2 = LightNet().to(dev); net2.load_state_dict(torch.load(p2))
else: net2 = train(TR2, STEPS2, 7, False); torch.save(net2.state_dict(), p2)

# test: phase-2 net alone and the average of both nets (as installed in the program)
class Pair:
    def __init__(self, a, b): self.a, self.b = a, b
_probs = probs
def probs(net, f, *a, **k):
    if isinstance(net, Pair): return (_probs(net.a, f, *a, **k) + _probs(net.b, f, *a, **k)) / 2
    return _probs(net, f, *a, **k)
models = [("train+val net", net2, TH), ("pair (as installed)", Pair(net1, net2), TH)]
if TYPE == "50" and BANDV == "band":                       # installed detector C (trained before removing 22-kHz calls)
    V3_ = os.path.expanduser("~/perch_work/v3"); thC = json.load(open(os.path.join(V3_, "light_band_cur_thresholds.json")))
    c1, c2 = LightNet().to(dev), LightNet().to(dev); c1.load_state_dict(torch.load(os.path.join(V3_, "light_band_cur_tr.pt"))); c2.load_state_dict(torch.load(os.path.join(V3_, "light_band_cur_trval.pt")))
    models.append(("installed C (before)", Pair(c1, c2), thC))
res, counts = {}, {}
for name, n_, th in models:
    for tset, fl in TESTS:
        d = dets(n_, fl, th["thr_activity"], th["thr_onset"]); d = d[d.p_mean >= th["conf"]].reset_index(drop=True)
        r, cnt = score(d, fl); res[f"{TAG} {name} | {tset}"] = r; counts[f"{TAG} {name}"] = pd.concat([counts.get(f"{TAG} {name}", pd.Series(dtype=int)), cnt["pred"].astype(int)])
if TYPE == "22":                                           # detections in C3188 test recordings (no 22-kHz annotations)
    d = dets(Pair(net1, net2), files["test"], ta, to); d = d[d.p_mean >= conf]
    pd.DataFrame({"detections_22kHz": d.groupby("sound.files").size().reindex(files["test"]).fillna(0).astype(int),
                  "minutes": [spec[f].shape[1] * HOP_S / 60 for f in files["test"]]}).to_csv(os.path.join(OUTD, f"c3188_test_{TAG}.csv"))
    print("detections in C3188 test recordings:", len(d), flush=True)
R = pd.DataFrame(res).T; R.round(4).to_csv(os.path.join(OUTD, f"test_{TAG}.csv"))
fl_all = [f for _, fl in TESTS for f in fl]
C = pd.DataFrame(counts); C.insert(0, "manual", gt_calls(fl_all).groupby("sound.files").size().reindex(C.index).fillna(0).astype(int))
C.to_csv(os.path.join(OUTD, f"test_counts_{TAG}.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string()); print(C.to_string())
