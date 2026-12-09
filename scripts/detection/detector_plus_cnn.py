"""Detector (frame_detector_v2) + CNN sub-unit classifier, evaluated on held-out recording sessions.

1. CNN (ImageNet ResNet18) retrained on manual sub-units of the TRAINING sessions only. Input: 100-ms
   native-resolution spectrogram window (as in scripts/cnn) + a TIME-ONLY mask of the sub-unit (the
   detector gives start/end but no frequency range); mask edges jittered +-3 frames during training
   so the CNN tolerates detection errors. Epoch chosen on the val sessions.
2. Detector v2 finds calls and splits them into sub-units (onset peaks) in the test recordings.
3. Each detected sub-unit is classified by: (a) detector class probabilities, (b) CNN, (c) average.
   Call subtype = step-2 rule on the sub-unit sequence (lookup from training calls).
Also reported: CNN accuracy on the MANUAL sub-units of the test sessions (new rats, manual boundaries).

Usage: python detector_plus_cnn.py <out_dir>
"""
import sys, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision, soundfile as sf
from scipy.signal import stft
from scipy.ndimage import zoom
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)

# ---- reuse data, model, decoding and matching code from the detector (spectrograms only for val + test)
src = open(os.path.join(HERE, "frame_detector_v2.py")).read()
src = src.replace("for _, r in split.iterrows():", 'for _, r in split[split.set != "train"].iterrows():')
src = src.replace('tr_len = np.array([spec[f].shape[1] for f in files["train"]], float)', "")
pre = src[:src.index("# ---------------- training")]
sys.argv = ["x", out_dir]
exec(pre)  # defines split, su, spec, files, Net, predict_file, decode helpers, match, rule, gt_calls, CLASSES ...
torch.manual_seed(1); np.random.seed(1)

# ---- CNN spectrogram windows (same settings as scripts/cnn/make_subunit_spectrograms.py)
SRc, NFFTc, HOPc, WIN_S = 250000, 512, 128, 0.100
fq = np.fft.rfftfreq(NFFTc, 1 / SRc); fs_ = (fq >= 15000) & (fq <= 120000)
NFc, NTc = int(fs_.sum()), int(WIN_S * SRc / HOPc) + 1

def windows(x, starts, ends):
    imgs = np.zeros((len(starts), NFc, NTc), np.float16); tb = np.zeros((len(starts), 2), np.float32)
    for i, (s, e) in enumerate(zip(starts, ends)):
        win = max(WIN_S, e - s + 0.010); c = (s + e) / 2
        a, b = int((c - win / 2) * SRc), int((c + win / 2) * SRc)
        seg = np.zeros(b - a, np.float32); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
        _, _, S = stft(seg, fs=SRc, nperseg=NFFTc, noverlap=NFFTc - HOPc, boundary=None, padded=False)
        db = 20 * np.log10(np.abs(S[fs_]) + 1e-10); db -= np.median(db, axis=1, keepdims=True); db = np.clip(db, 0, 40) / 40
        if db.shape[1] != NTc:
            db = zoom(db, (1, NTc / db.shape[1]), order=1)[:, :NTc]
            if db.shape[1] < NTc: db = np.pad(db, ((0, 0), (0, NTc - db.shape[1])))
        imgs[i] = db[::-1]
        tb[i] = [(s - (c - win / 2)) / win, (e - (c - win / 2)) / win]
    return imgs, tb

def file_windows(df):
    """df with sound.files, start, end -> images, time boxes (in df order)"""
    I = np.zeros((len(df), NFc, NTc), np.float16); T = np.zeros((len(df), 2), np.float32)
    for f, idx in df.groupby("sound.files").groups.items():
        x, _ = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32"); pos = df.index.get_indexer(idx)
        I[pos], T[pos] = windows(x, df.loc[idx, "start"].values, df.loc[idx, "end"].values)
    return I, T

t0 = time.time()
full_split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv"))
setmap = dict(zip(full_split.flac, full_split.set))
man = su.copy(); man["set"] = man["sound.files"].map(setmap); man = man.reset_index(drop=True)
Im, Tm = file_windows(man)
print(f"manual sub-unit windows: {len(man)} ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---- CNN training (train sessions), epoch selection on val sessions
dev = "cuda"
Xg = torch.from_numpy(Im).to(dev); ym = torch.tensor(man["subtype.label"].map({c: i for i, c in enumerate(CLASSES)}).values, device=dev)

def make_batch(X, T, idx, augment):
    s = X[idx].float(); n = len(idx)
    cols = torch.arange(NTc, device=dev).view(1, -1).float()
    t0_ = torch.from_numpy(T[idx, 0] * (NTc - 1)).to(dev).view(-1, 1); t1_ = torch.from_numpy(T[idx, 1] * (NTc - 1)).to(dev).view(-1, 1)
    if augment:
        t0_ = t0_ + torch.randint(-3, 4, (n, 1), device=dev); t1_ = t1_ + torch.randint(-3, 4, (n, 1), device=dev)
    m = ((cols >= t0_.floor()) & (cols <= t1_.ceil())).float().unsqueeze(1).expand(n, NFc, NTc)
    if augment:
        dt, df_ = np.random.randint(-6, 7), np.random.randint(-4, 5)
        s = torch.roll(s, (df_, dt), (1, 2)); m = torch.roll(m, dt, 2)
        s = s * (0.8 + 0.4 * torch.rand(n, 1, 1, device=dev))
    return (torch.stack([s, m, s], 1) - 0.3) / 0.3

@torch.no_grad()
def cnn_predict(net, X, T):
    net.eval(); out = []
    for i in range(0, len(X), 512):
        idx = np.arange(i, min(i + 512, len(X)))
        out.append(torch.softmax(net(make_batch(X, T, idx, False)), 1).cpu().numpy())
    return np.concatenate(out)

tr = np.where(man.set == "train")[0]; va = np.where(man.set == "val")[0]
net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(net.fc.in_features, 3); net = net.to(dev)
EP, BS = 15, 128
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=EP * int(np.ceil(len(tr) / BS)))
lossf = nn.CrossEntropyLoss(label_smoothing=0.05); best, best_state = -1, None
Xva = Xg[va]; Tva = Tm[va]
for ep in range(EP):
    net.train(); perm = np.random.permutation(tr)
    for i in range(0, len(perm), BS):
        b = perm[i:i + BS]; loss = lossf(net(make_batch(Xg, Tm, b, True)), ym[b])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    acc = (cnn_predict(net, Xva, Tva).argmax(1) == ym[va].cpu().numpy()).mean()
    if acc > best: best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    print(f"cnn epoch {ep + 1} val sub-unit acc {acc:.3f}", flush=True)
net.load_state_dict(best_state); torch.save(best_state, os.path.expanduser("~/perch_work/det/subunit_cnn_timemask_v2.pt"))
del Xg; torch.cuda.empty_cache()

te = np.where(man.set == "test")[0]
p_man = cnn_predict(net, torch.from_numpy(Im[te]).to(dev), Tm[te])
yte = man["subtype.label"].values[te]; pred_man = np.array(CLASSES)[p_man.argmax(1)]
summary = {"cnn_subunit_acc_manual_boundaries_test": accuracy_score(yte, pred_man), "cnn_subunit_kappa_manual_boundaries_test": cohen_kappa_score(yte, pred_man)}
# subtype from CNN-classified manual sub-units (manual boundaries, new sessions)
mt = man.iloc[te].assign(pred=pred_man).sort_values(["call_id", "start"])
gm = mt.groupby("call_id").agg(seq=("pred", "-".join), subtype=("subtype", "first"))
summary["subtype_acc_cnn_manual_boundaries_test"] = accuracy_score(gm.subtype, gm.seq.map(rule))
summary["subtype_balacc_cnn_manual_boundaries_test"] = balanced_accuracy_score(gm.subtype, gm.seq.map(rule))
print(summary, flush=True)

# ---- detector v2 on test recordings: calls split into sub-units
det = Net().to(dev); det.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/frame_detector_v2.pt")))
g = pd.read_csv(os.path.join(P, "output/frame_detector_v2/val_threshold_grid.csv"))
thr_a = g.sort_values("f1").thr_activity.iloc[-1]; thr_o = g[g.thr_activity == thr_a].sort_values("subtype_acc_matched").thr_onset.iloc[-1]
print("detector thresholds", thr_a, thr_o, flush=True)

def decode_units(p):
    act = median_filter(p[0], 3) > thr_a
    d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 3; st, en = st[keep], en[keep]
    calls = []
    for a, b in zip(st, en):
        if calls and a - calls[-1][1] < GAP_FR: calls[-1][1] = b
        else: calls.append([a, b])
    on = p[4]; peaks = (on > thr_o) & (on == maximum_filter1d(on, 7)); rows = []
    for k, (a, b) in enumerate(calls):
        bnd = [j for j in np.where(peaks[max(a - 2, 0):b - 2])[0] + max(a - 2, 0)]
        bnd = sorted(set([a] + [j for j in bnd if j - a >= 4]))
        bnd = [j for i, j in enumerate(bnd) if i == 0 or j - bnd[i - 1] >= 4]
        edges = bnd + [b]
        for i in range(len(bnd)):
            e0, e1 = edges[i], max(edges[i + 1], edges[i] + 1)
            rows.append(dict(call=k, call_start=frame_to_time(a) - HOP_S / 2, call_end=frame_to_time(b - 1) + HOP_S / 2,
                             start=frame_to_time(e0) - HOP_S / 2, end=frame_to_time(e1 - 1) + HOP_S / 2,
                             **{f"det_p_{c}": p[1 + j, e0:e1].mean() for j, c in enumerate(CLASSES)}))
    return pd.DataFrame(rows)

units = []
for f in files["test"]:
    u = decode_units(predict_file(det, f)); u["sound.files"] = f; units.append(u)
units = pd.concat(units, ignore_index=True)
Iu, Tu = file_windows(units)
pc = cnn_predict(net, torch.from_numpy(Iu).to(dev), Tu)
for j, c in enumerate(CLASSES): units[f"cnn_p_{c}"] = pc[:, j]
pdet = units[[f"det_p_{c}" for c in CLASSES]].values
sources = {"detector": pdet, "cnn": pc, "average": (pdet / pdet.sum(1, keepdims=True) + pc) / 2}

gt = gt_calls(files["test"]).reset_index(drop=True); labels = sorted(gt.subtype.unique())
rows, reps = [], []
for name, pr in sources.items():
    units["lab"] = np.array(CLASSES)[pr.argmax(1)]
    calls = units.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), seq=("lab", "-".join)).reset_index()
    m = match(calls, gt); ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
    mp, mg = calls.loc[ip].reset_index(drop=True), gt.loc[ig].reset_index(drop=True); ps = mp.seq.map(rule)
    rows.append({"subunit_classifier": name, "gt_calls": len(gt), "pred_calls": len(calls), "recall": len(m) / len(gt), "precision": len(m) / len(calls),
                 "sequence_correct": np.mean(mp.seq.values == mg.seq.values), "subtype_acc_matched": accuracy_score(mg.subtype, ps),
                 "subtype_balacc_matched": balanced_accuracy_score(mg.subtype, ps), "subtype_kappa_matched": cohen_kappa_score(mg.subtype, ps),
                 "detected_and_correct_subtype": np.sum(mg.subtype.values == ps.values) / len(gt)})
    rep = pd.DataFrame(classification_report(mg.subtype, ps, labels=labels, output_dict=True, zero_division=0)).T.loc[labels]
    rep["recall_all_gt_calls"] = [np.sum((mg.subtype == l) & (ps == l)) / np.sum(gt.subtype == l) for l in labels]
    rep.insert(0, "subunit_classifier", name); reps.append(rep.reset_index(names="subtype"))
res = pd.DataFrame(rows); print(res.round(3).to_string(index=False))
res.round(4).to_csv(os.path.join(out_dir, "summary_detector_plus_cnn.csv"), index=False)
pd.concat(reps).round(3).to_csv(os.path.join(out_dir, "per_subtype_detector_plus_cnn.csv"), index=False)
pd.Series(summary).round(4).to_csv(os.path.join(out_dir, "cnn_manual_boundaries_test.csv"), header=["value"])
print(pd.concat(reps)[["subunit_classifier", "subtype", "recall_all_gt_calls"]].round(2).to_string(index=False))
