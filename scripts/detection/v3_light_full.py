"""Light call detector retrained on train + val (fixed schedule, final weights) + false-positive filters.
Filters (chosen with the train-only model on val / from the manual calls):
  confidence: mean activity probability of the detection >= CONF_THR (best val F1 region: 0.675-0.725)
  frequency:  median peak frequency of the detection >= 32 kHz (0.6% of manual calls are below; removes
              fragments of long ~22-30 kHz tones: 22-kHz calls / tonal noise)
Evaluated on the untouched test sessions. Output: ~/perch_work/v3/light_det_trval.pt, output/v3_light/"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_light.py")).read()
exec(src[:src.index("net = LightNet().to(dev)")])
import json
CONF_THR, FMIN = 0.70, 32.0; STEPS_F = 9000
th = json.load(open(os.path.join(V3, "light_det_thresholds.json"))); ta, to = th["thr_activity"], th["thr_onset"]
out_pt = os.path.join(V3, "light_det_trval.pt")
if not os.path.exists(out_pt):
    trf = files["train"] + files["val"]
    ev = [(f, int(time_to_frame(s))) for f, s in zip(calls_all_f["sound.files"], calls_all_f.start) if f in set(trf)]
    ln = np.array([spec[f].shape[1] for f in trf], float)
    torch.manual_seed(7); rng = np.random.default_rng(7)
    net = LightNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS_F)
    PW = torch.tensor([1, 5, 5], device=dev).view(1, 3, 1).float(); t0 = time.time()
    for step in range(1, STEPS_F + 1):
        net.train(); x, y = batch()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=PW)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if step % 1000 == 0: print(f"step {step} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save(net.state_dict(), out_pt)

def dets(net, fl):
    rows = []
    for f in fl:
        p = probs(net, f); c = decode_calls(p, ta, to); S = spec[f]
        a = np.clip(np.round(time_to_frame(c.start)).astype(int), 0, p.shape[1] - 1); b = np.clip(np.round(time_to_frame(c.end)).astype(int), a + 1, p.shape[1])
        c["p_mean"] = [p[0, i:j].mean() for i, j in zip(a, b)]
        c["peak_khz"] = [np.median(row_to_freq(S[:, i:j].argmax(0))) for i, j in zip(a, b)]
        c["sound.files"] = f; rows.append(c)
    return pd.concat(rows, ignore_index=True)

gt = gt_calls(files["test"]).reset_index(drop=True); res = {}; per_rec = {}
for name, pt in [("light, train only", "light_det.pt"), ("light, train+val", "light_det_trval.pt")]:
    net = LightNet().to(dev); net.load_state_dict(torch.load(os.path.join(V3, pt))); d = dets(net, files["test"])
    for filt, k in [("no filter", np.ones(len(d), bool)), ("frequency >= 32 kHz", d.peak_khz >= FMIN),
                    (f"confidence >= {CONF_THR}", d.p_mean >= CONF_THR), ("frequency + confidence", (d.peak_khz >= FMIN) & (d.p_mean >= CONF_THR))]:
        dd = d[k].reset_index(drop=True); m = match(dd, gt); ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
        cnt = pd.DataFrame({"gt": gt.groupby("sound.files").size(), "pred": dd.groupby("sound.files").size()}).reindex(files["test"]).fillna(0)
        low = cnt[cnt["gt"] <= 20]
        res[f"{name} | {filt}"] = {"recall": len(m) / len(gt), "precision": len(m) / len(dd), "f1": 2 * len(m) / (len(gt) + len(dd)),
                                  "onset_err_ms": np.median(np.abs(dd.start.values[ip] - gt.start.values[ig])) * 1000,
                                  "offset_err_ms": np.median(np.abs(dd.end.values[ip] - gt.end.values[ig])) * 1000,
                                  "count_ccc": ccc_(cnt["gt"].values, cnt["pred"].values),
                                  "low_rec_true": int(low["gt"].sum()), "low_rec_detected": int(low["pred"].sum())}
        per_rec[f"{name} | {filt}"] = cnt["pred"].astype(int)
R = pd.DataFrame(res).T; R.round(4).to_csv(os.path.join(OUTD, "test_filters_trval.csv"))
pc = pd.DataFrame(per_rec); pc.insert(0, "manual", gt.groupby("sound.files").size().reindex(files["test"]).fillna(0).astype(int))
pc.to_csv(os.path.join(OUTD, "test_counts_filters.csv"))
pd.set_option("display.width", 250); print(R.round(3).to_string())
print(pc[[c for c in pc.columns if c == "manual" or c.endswith("no filter") or c.endswith("frequency + confidence")]].to_string())
