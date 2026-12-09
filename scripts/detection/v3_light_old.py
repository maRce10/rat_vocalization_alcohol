"""Light call detector (band-pass 30-115 kHz) retrained with the external no-bedding data set (old ohun project,
figshare 12988730, 12 open-field recordings, 11274 whole calls; see old_usv_prep.py).
Old recordings split: 8 for training, 4 held out as an external test (different experiment / year / recorder settings).
Model A = current light_band_trval.pt (train+val C3188). Model B = same recipe, train+val C3188 + 8 old recordings.
Both evaluated on the C3188 test sessions and on the 4 held-out old recordings (thresholds as in light_band_thresholds.json).
Output: ~/perch_work/v3/light_band_old.pt, output/v3_light/test_old_data.csv"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light_band.py")).read()
exec(src[:src.index("# phase 1")])
OLD = os.path.expanduser("~/perch_work/old_usv")
oc = pd.read_csv(os.path.join(OLD, "old_calls.csv"))
OLD_TEST = ["T0000004.flac", "T0000010.flac", "T0000012.flac", "T0000013.flac"]
OLD_TRAIN = sorted(set(oc["sound.files"]) - set(OLD_TEST))
for f in OLD_TRAIN + OLD_TEST:
    s = file_spectrogram_long(os.path.join(OLD, "recs", f)); s[OUT_ROWS] = 0; spec[f] = s
    T = s.shape[1]; y = np.zeros((3, T), np.uint8)
    for a, b in zip(oc.start[oc["sound.files"] == f], oc.end[oc["sound.files"] == f]):
        f0 = int(np.clip(np.round(time_to_frame(a)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(b)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1, max(f0 - 1, 0):f0 + 2] = 1; y[2, max(f1 - 2, 0):f1 + 1] = 1
    ctarg[f] = y
calls_all_f = pd.concat([calls_all_f, oc[oc["sound.files"].isin(OLD_TRAIN)][["sound.files", "start", "end"]]], ignore_index=True)
print("old recordings ready", flush=True)
_gt = gt_calls
def gt_calls(fl):
    o = [f for f in fl if f in set(oc["sound.files"])]
    return pd.concat([_gt([f for f in fl if f not in o]), oc[oc["sound.files"].isin(o)]], ignore_index=True)
th = json.load(open(os.path.join(V3, "light_band_thresholds.json"))); ta, to, conf = th["thr_activity"], th["thr_onset"], th["conf"]
pA = os.path.join(V3, "light_band_trval.pt"); netA = LightNet().to(dev); netA.load_state_dict(torch.load(pA))
pB = os.path.join(V3, "light_band_old.pt")
if os.path.exists(pB): netB = LightNet().to(dev); netB.load_state_dict(torch.load(pB))
else: netB = train(files["train"] + files["val"] + OLD_TRAIN, 12000, 7, False); torch.save(netB.state_dict(), pB)
res = {}
for name, n_ in [("A: C3188 only (current)", netA), ("B: C3188 + old no-bedding", netB)]:
    for tset, fl in [("C3188 test", files["test"]), ("old no-bedding test", OLD_TEST)]:
        d = dets(n_, fl, ta, to); d = d[d.p_mean >= conf].reset_index(drop=True)
        r, cnt = score(d, fl); res[f"{name} | {tset}"] = r
        if tset.startswith("old"): print(name, cnt.astype(int).to_string(), flush=True)
R = pd.DataFrame(res).T; R.round(4).to_csv(os.path.join(OUTD, "test_old_data.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string())
