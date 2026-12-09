"""Step F: retrain the simple ensemble on train + val recordings (more data) and compare on the untouched test set.
K model sets (detector, sub-unit CNN, call CNN) with different seeds, trained on all 60 train+val recordings
with a fixed schedule (no checkpoint selection: final weights of the one-cycle schedule).
Compared on test (M0 fusion: 0.7 call CNN + 0.3 sequence rule, thresholds 0.6 / 0.6):
  v2 (1 model set) | ens (v2 + 3 fold models) | full (K train+val models) | all (v2 + folds + full)
plus per-recording subtype-count congruence for each.
Models: ~/perch_work/v3/full{k}_{det,sub,call}.pt ; results: output/v3_full/"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
exec(open(os.path.join(HERE, "v3_oof.py")).read())          # spectrograms, manual windows, training functions (OOF folds are cached)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from v3_congruence import congruence
OUTD = os.path.join(P, "output/v3_full")
K = 4; TRV = files["train"] + files["val"]
SMOKE = os.environ.get("SMOKE") == "1"; EP_SUB, EP_CALL, PFX = 15, 20, "full"
if SMOKE: K, DET_STEPS, EP_SUB, EP_CALL, PFX = 1, 20, 1, 1, "smoke"; files["test"] = files["test"][:2]; OUTD = os.path.join(V3, "smoke")

os.makedirs(OUTD, exist_ok=True)
# fixed-schedule versions (no validation selection)
def train_detector_full(train_files, seed):
    torch.manual_seed(seed); r_ = np.random.default_rng(seed)
    tsu = su[su["sound.files"].isin(train_files)]
    ev = [(f, int(time_to_frame(s))) for f, s in zip(tsu["sound.files"], tsu.start)]
    ln = np.array([spec[f].shape[1] for f in train_files], float)
    def batch():
        X = np.zeros((BS, NF, CROP), np.uint8); Yb = np.zeros((BS, 6, CROP), np.uint8)
        for b in range(BS):
            if r_.random() < 0.7:
                f, c = ev[r_.integers(len(ev))]; s0 = c - r_.integers(100, CROP - 100)
            else:
                f = train_files[r_.choice(len(ln), p=ln / ln.sum())]; s0 = r_.integers(0, spec[f].shape[1] - CROP)
            s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Yb[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
        x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Yb).to(dev).float()
        x = torch.roll(x, int(r_.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
        return x.clamp(0, 1), y
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=DET_STEPS)
    for step in range(1, DET_STEPS + 1):
        net.train(); x, y = batch()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=POS_W)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
    return net

def train_cnn_full(X, T, y, tr_idx, k, epochs, bs, jitter, weighted, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = resnet(k); Xg = torch.from_numpy(X).to(dev); yg = torch.tensor(y, device=dev); w = None
    if weighted:
        cnt = np.bincount(y[tr_idx], minlength=k); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=epochs * int(np.ceil(len(tr_idx) / bs)))
    lf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; loss = lf(net(make_batch(Xg, T, b, True, jitter)), yg[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    del Xg; torch.cuda.empty_cache(); return net

s_tr = np.where(man["sound.files"].isin(TRV))[0]; c_tr = np.where(calls_m["sound.files"].isin(TRV))[0]
for k in range(K):
    paths = [os.path.join(V3, f"{PFX}{k}_{nm}.pt") for nm in ("det", "sub", "call")]
    if all(os.path.exists(p_) for p_ in paths): continue
    t0 = time.time(); print(f"full model {k}: {len(TRV)} recordings", flush=True)
    det = train_detector_full(TRV, 100 + k); torch.save(det.state_dict(), paths[0]); del det; torch.cuda.empty_cache()
    sub_net = train_cnn_full(Im, Tm, ysub, s_tr, 3, EP_SUB, 128, 3, False, 200 + k); torch.save(sub_net.state_dict(), paths[1]); del sub_net
    call_net = train_cnn_full(Ic, Tc, ycall, c_tr, len(LAB), EP_CALL, 64, 4, True, 300 + k); torch.save(call_net.state_dict(), paths[2]); del call_net
    torch.cuda.empty_cache(); print(f"  done ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---------- ensembles on test
SETS = {"v2": [("~/perch_work/det/frame_detector_v2.pt", "~/perch_work/det/subunit_cnn_timemask_v2.pt", "~/perch_work/det/call_cnn_v2.pt")],
        "folds": [tuple(os.path.join(V3, f"fold{k}_{nm}.pt") for nm in ("det", "sub", "call")) for k in range(3)],
        "full": [tuple(os.path.join(V3, f"{PFX}{k}_{nm}.pt") for nm in ("det", "sub", "call")) for k in range(K)]}
if SMOKE: SETS["folds"] = SETS["folds"][:1]
ENS = {"v2": SETS["v2"], "ens (v2 + 3 folds)": SETS["v2"] + SETS["folds"], f"full ({K} train+val)": SETS["full"],
       "all (v2 + folds + full)": SETS["v2"] + SETS["folds"] + SETS["full"]}

def ens_predict(model_sets, fl):
    dets, subs, calls = [], [], []
    for d, s, c in model_sets:
        n = Net().to(dev); n.load_state_dict(torch.load(os.path.expanduser(d))); dets.append(n)
        n = resnet(3); n.load_state_dict(torch.load(os.path.expanduser(s))); subs.append(n)
        n = resnet(len(LAB)); n.load_state_dict(torch.load(os.path.expanduser(c))); calls.append(n)
    U = []
    for f in fl:
        u = decode_units(np.mean([predict_file(d, f) for d in dets], 0))
        if len(u): u["sound.files"] = f; U.append(u)
    u = pd.concat(U, ignore_index=True); Iu, Tu = file_windows(u, **SUB_KW)
    pc = np.mean([cnn_predict(n, Iu, Tu) for n in subs], 0)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pdt = pdt / pdt.sum(1, keepdims=True)
    u["lab"] = np.array(CLASSES)[((pc + pdt) / 2).argmax(1)]
    c = u.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), seq=("lab", "-".join)).reset_index()
    Ik, Tk = file_windows(c, **CALL_KW); pk = np.mean([cnn_predict(n, Ik, Tk) for n in calls], 0)
    R = np.stack([(c.seq.map(rule) == l).values for l in LAB], 1).astype(float)
    c["pred"] = np.array(LAB)[(0.7 * pk + 0.3 * R).argmax(1)]
    return c

gt_te = gt_calls(files["test"]).reset_index(drop=True)
rows, pers, cong_rows, psub, prec = [], {}, [], [], []
for name, ms in ENS.items():
    t0 = time.time(); c = ens_predict(ms, files["test"]); m = match(c, gt_te)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]; ps, ys = c.pred.values[ip], gt_te.subtype.values[ig]
    rows.append({"method": name, "n_model_sets": len(ms), "recall": len(m) / len(gt_te), "precision": len(m) / len(c),
                 "subtype_acc": accuracy_score(ys, ps), "subtype_balacc": balanced_accuracy_score(ys, ps),
                 "kappa": cohen_kappa_score(ys, ps), "detected_and_correct": np.sum(ys == ps) / len(gt_te)})
    pers[name] = {l: np.sum((ys == l) & (ps == l)) / np.sum(gt_te.subtype == l) for l in LAB}
    sp, rp, ov, _ = congruence(gt_te, c[["sound.files", "pred"]], LAB, files["test"])
    r_ = rp[rp.n_true >= 20]; ov["mean_prop_overlap_n20"] = r_.prop_overlap.mean()
    cong_rows.append({"method": name, **ov}); psub.append(sp.assign(method=name)); prec.append(rp.assign(method=name))
    print(f"{name}: {rows[-1]['subtype_acc']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
res = pd.DataFrame(rows); cong = pd.DataFrame(cong_rows)
res.round(4).to_csv(os.path.join(OUTD, "test_summary.csv"), index=False)
pd.DataFrame(pers).round(3).to_csv(os.path.join(OUTD, "test_per_subtype_detected_and_correct.csv"))
cong.round(4).to_csv(os.path.join(OUTD, "test_congruence_overall.csv"), index=False)
pd.concat(psub).round(4).to_csv(os.path.join(OUTD, "test_congruence_per_subtype.csv"), index=False)
pd.concat(prec).round(4).to_csv(os.path.join(OUTD, "test_congruence_per_recording.csv"))
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False)); print(cong.round(3).to_string(index=False)); print(pd.DataFrame(pers).round(2).to_string())
