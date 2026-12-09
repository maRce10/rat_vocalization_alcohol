"""Light call detector with a band-pass input: spectrogram rows outside BAND (frequency range of the 50-kHz calls
in the training annotations) are set to 0, so 22-kHz calls and low-frequency noise are not seen by the model.
BAND = 30-115 kHz: 1st percentile of the sub-unit bottom frequency (29.8 kHz; only 17 of 16506 sub-units lie
entirely below 30 kHz) and maximum top frequency (114.5 kHz).
Phase 1: train sessions, checkpoint + thresholds on val, evaluation on test.
Phase 2: train + val sessions (fixed schedule), evaluation on test. Optional confidence filter (val-chosen).
Output: ~/perch_work/v3/light_band_{tr,trval}.pt + light_band_thresholds.json, output/v3_light/test_band.csv"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light.py")).read()
exec(src[:src.index("net = LightNet().to(dev)")])
import json
BAND = (30.0, 115.0)
rf = row_to_freq(np.arange(NF)); OUT_ROWS = (rf < BAND[0]) | (rf > BAND[1])
for f in spec: spec[f][OUT_ROWS] = 0
print(f"band-pass {BAND} kHz: {OUT_ROWS.sum()} of {NF} rows set to 0", flush=True)
PW = torch.tensor([1, 5, 5], device=dev).view(1, 3, 1).float()

def train(train_files, steps, seed, select_on_val):
    global trf, ev, ln, rng
    trf = train_files; ev = [(f, int(time_to_frame(s))) for f, s in zip(calls_all_f["sound.files"], calls_all_f.start) if f in set(trf)]
    ln = np.array([spec[f].shape[1] for f in trf], float); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = LightNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps); best, state = -1, None; t0 = time.time()
    for step in range(1, steps + 1):
        net.train(); x, y = batch()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=PW)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if step % 1000 == 0 and step >= 4000:
            msg = f"step {step} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)"
            if select_on_val:
                r, _ = ev_calls({f: probs(net, f) for f in files["val"]}, files["val"], 0.5, 0.5); msg += f" val F1 {r['f1']:.3f}"
                if r["f1"] > best: best, state = r["f1"], {k: v.clone() for k, v in net.state_dict().items()}
            print(msg, flush=True)
    if select_on_val: net.load_state_dict(state)
    return net

def dets(net, fl, ta, to):
    rows = []
    for f in fl:
        p = probs(net, f); c = decode_calls(p, ta, to)
        a = np.clip(np.round(time_to_frame(c.start)).astype(int), 0, p.shape[1] - 1); b = np.clip(np.round(time_to_frame(c.end)).astype(int), a + 1, p.shape[1])
        c["p_mean"] = [p[0, i:j].mean() for i, j in zip(a, b)]; c["sound.files"] = f; rows.append(c)
    return pd.concat(rows, ignore_index=True)

def score(d, fl):
    gt = gt_calls(fl).reset_index(drop=True); m = match(d, gt); ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
    cnt = pd.DataFrame({"gt": gt.groupby("sound.files").size(), "pred": d.groupby("sound.files").size()}).reindex(fl).fillna(0)
    low = cnt[cnt["gt"] <= 20]
    return {"recall": len(m) / len(gt), "precision": len(m) / max(len(d), 1), "f1": 2 * len(m) / (len(gt) + len(d)),
            "onset_err_ms": np.median(np.abs(d.start.values[ip] - gt.start.values[ig])) * 1000,
            "offset_err_ms": np.median(np.abs(d.end.values[ip] - gt.end.values[ig])) * 1000,
            "count_ccc": ccc_(cnt["gt"].values, cnt["pred"].values), "low_rec_true": int(low["gt"].sum()), "low_rec_detected": int(low["pred"].sum())}, cnt

# phase 1
p1 = os.path.join(V3, "light_band_tr.pt")
if os.path.exists(p1): net1 = LightNet().to(dev); net1.load_state_dict(torch.load(p1))
else: net1 = train(files["train"], STEPS, 5, True); torch.save(net1.state_dict(), p1)
vp = {f: probs(net1, f) for f in files["val"]}
G = pd.DataFrame([ev_calls(vp, files["val"], a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.5, 0.7, 0.9, 1.01]])
b = G.sort_values("f1").iloc[-1]; ta, to = float(b.thr_activity), float(b.thr_onset)
dv = dets(net1, files["val"], ta, to)
cg = pd.DataFrame([{"conf": c, **score(dv[dv.p_mean >= c].reset_index(drop=True), files["val"])[0]} for c in np.round(np.arange(0.5, 0.91, 0.05), 2)])
conf = float(cg.sort_values("f1").conf.iloc[-1]); print("val thresholds:", ta, to, "confidence:", conf, flush=True)
json.dump({"thr_activity": ta, "thr_onset": to, "conf": conf, "band_khz": BAND}, open(os.path.join(V3, "light_band_thresholds.json"), "w"))
# phase 2
p2 = os.path.join(V3, "light_band_trval.pt")
if os.path.exists(p2): net2 = LightNet().to(dev); net2.load_state_dict(torch.load(p2))
else: net2 = train(files["train"] + files["val"], 9000, 7, False); torch.save(net2.state_dict(), p2)
res, counts = {}, {}
for name, n_ in [("band-pass, train only", net1), ("band-pass, train+val", net2)]:
    d = dets(n_, files["test"], ta, to)
    for filt, k in [("no filter", np.ones(len(d), bool)), (f"confidence >= {conf}", d.p_mean.values >= conf)]:
        r, cnt = score(d[k].reset_index(drop=True), files["test"]); res[f"{name} | {filt}"] = r; counts[f"{name} | {filt}"] = cnt["pred"].astype(int)
R = pd.DataFrame(res).T
prev = os.path.join(OUTD, "test_filters_trval.csv")
if os.path.exists(prev): R = pd.concat([pd.read_csv(prev, index_col=0), R])
R.round(4).to_csv(os.path.join(OUTD, "test_band.csv"))
C = pd.DataFrame(counts); C.insert(0, "manual", gt_calls(files["test"]).groupby("sound.files").size().reindex(files["test"]).fillna(0).astype(int))
C.to_csv(os.path.join(OUTD, "test_counts_band.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string()); print(C.to_string())
