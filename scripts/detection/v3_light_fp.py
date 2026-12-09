"""False positives of the light call detector (test sessions): types, confidence filter, spectrogram examples."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light.py")).read()
exec(src[:src.index("net = LightNet().to(dev)")])          # data, model class, decoding, evaluation helpers
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
th = json.load(open(os.path.join(V3, "light_det_thresholds.json"))); ta, to = th["thr_activity"], th["thr_onset"]
net = LightNet().to(dev); net.load_state_dict(torch.load(os.path.join(V3, "light_det.pt")))

def detections(fl):
    rows = []
    for f in fl:
        p = probs(net, f); c = decode_calls(p, ta, to)
        a = np.clip(np.round(time_to_frame(c.start)).astype(int), 0, p.shape[1] - 1); b = np.clip(np.round(time_to_frame(c.end)).astype(int), a + 1, p.shape[1])
        c["p_mean"] = [p[0, i:j].mean() for i, j in zip(a, b)]; c["p_max"] = [p[0, i:j].max() for i, j in zip(a, b)]
        S = spec[f]; c["energy"] = [S[:, i:j].max(0).mean() / 255 for i, j in zip(a, b)]
        c["dur_ms"] = (c.end - c.start) * 1000; c["sound.files"] = f; rows.append(c)
    d = pd.concat(rows, ignore_index=True); gt = gt_calls(fl).reset_index(drop=True); m = match(d, gt)
    d["tp"] = False; d.loc[[a for a, _, _ in m], "tp"] = True
    ov = []                                                 # any temporal overlap with a manual call?
    for i, r in d.iterrows():
        g = gt[gt["sound.files"] == r["sound.files"]]; ov.append(bool(((g.start < r.end) & (g.end > r.start)).any()))
    d["overlap_gt"] = ov; d["n_gt_rec"] = d["sound.files"].map(gt.groupby("sound.files").size()).fillna(0)
    return d, gt

dv, gv = detections(files["val"]); dt, gtt = detections(files["test"])
fp = dt[~dt.tp]
print(f"test: {len(dt)} detections, {dt.tp.sum()} TP, {len(fp)} FP; FP overlapping a manual call (boundary / split): {fp.overlap_gt.sum()}, "
      f"FP with no manual call: {(~fp.overlap_gt).sum()}")
print("FP without manual call by recording activity (manual calls in the recording):")
print(fp[~fp.overlap_gt].groupby(pd.cut(fp[~fp.overlap_gt].n_gt_rec, [-1, 20, 100, 10000], labels=["<= 20", "21-100", "> 100"]), observed=False).size().to_string())
print(dt.groupby("tp")[["p_mean", "p_max", "energy", "dur_ms"]].median().round(3).to_string())

# confidence filter: threshold on p_mean chosen on val (best F1), applied to test
def pr(d, gt, thr):
    k = d.p_mean >= thr; tp = (d.tp & k).sum(); return tp / len(gt), tp / max(k.sum(), 1)
rows = []
for thr in np.round(np.arange(0.60, 0.96, 0.025), 3):
    rv, pv = pr(dv, gv, thr); rt, pt = pr(dt, gtt, thr)
    kt = dt[dt.p_mean >= thr]; cnt = pd.DataFrame({"gt": gtt.groupby("sound.files").size(), "pred": kt.groupby("sound.files").size()}).reindex(files["test"]).fillna(0)
    rows.append({"thr_p_mean": thr, "val_recall": rv, "val_precision": pv, "val_f1": 2 * rv * pv / (rv + pv), "test_recall": rt, "test_precision": pt,
                 "test_f1": 2 * rt * pt / (rt + pt), "test_count_ccc": ccc_(cnt["gt"].values, cnt["pred"].values),
                 "test_false_in_low_rec": int(((kt.n_gt_rec <= 20) & ~kt.tp).sum())})
G = pd.DataFrame(rows); G.round(4).to_csv(os.path.join(OUTD, "confidence_filter.csv"), index=False)
pd.set_option("display.width", 250); print(G.round(3).to_string(index=False))

# spectrograms: FPs with no manual call (low-activity recordings first) and TPs for reference
def show(rows_, title, fn):
    n = len(rows_); fig, ax = plt.subplots(int(np.ceil(n / 6)), 6, figsize=(15, 2.6 * np.ceil(n / 6)))
    for a_, (_, r) in zip(ax.flat, rows_.iterrows()):
        c = (r.start + r.end) / 2; i = int(time_to_frame(c - 0.15)); j = int(time_to_frame(c + 0.15)); S = spec[r["sound.files"]][:, max(i, 0):j]
        a_.imshow(S, aspect="auto", cmap="gray_r", extent=[-150, 150, 15, 120], vmin=0, vmax=255)
        a_.axvline((r.start - c) * 1000, color="r", lw=0.6); a_.axvline((r.end - c) * 1000, color="r", lw=0.6)
        a_.set_title(f"{r['sound.files'][-9:-5]} {r.start:.2f}s p={r.p_mean:.2f}", fontsize=8); a_.tick_params(labelsize=6)
    for a_ in list(ax.flat)[n:]: a_.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(OUTD, fn), dpi=110); plt.close(fig)
nf = fp[~fp.overlap_gt].sort_values(["n_gt_rec", "p_mean"], ascending=[True, False])
show(nf.head(24), "Falsos positivos sin VUS anotada (grabaciones con poca actividad primero); eje y kHz, eje x ms", "fp_examples.png")
show(fp[fp.overlap_gt].sample(min(12, fp.overlap_gt.sum()), random_state=1), "Falsos positivos que se traslapan con una VUS anotada (límites)", "fp_overlap_examples.png")
show(dt[dt.tp].sample(12, random_state=1), "Verdaderos positivos (referencia)", "tp_examples.png")
dt.round(4).to_csv(os.path.join(OUTD, "test_detections_light.csv"), index=False)
