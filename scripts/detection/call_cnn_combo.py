"""Call-level CNN (whole detected call -> 8 subtypes) combined with the sub-unit sequence rule.

1. Call CNN (ImageNet ResNet18) trained on manual calls of the TRAINING sessions: window
   max(200 ms, duration + 20 ms) around the call, native resolution (STFT 512 / hop 128, 15-120 kHz),
   resized to 256 frames; channels [spectrogram, time mask of the call, spectrogram]. Call boundaries
   jittered +-2 ms in training (simulates detection error). Class-weighted loss (1/sqrt(n)).
   Epoch chosen on the manual calls of the val sessions.
2. Detector v2 finds calls and sub-units in val and test recordings; sub-units classified with the
   average of detector and time-mask sub-unit CNN probabilities (detector_plus_cnn.py); subtype from
   the sequence with the step-2 rule.
3. Fusion: p = w * call-CNN probabilities + (1 - w) * one-hot(rule subtype); w chosen on val detections.
Evaluated on the test sessions (same matching as frame_detector_v2.py).

Usage: python call_cnn_combo.py <out_dir>
"""
import sys, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision, soundfile as sf
from scipy.signal import stft
from scipy.ndimage import zoom
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
src = open(os.path.join(HERE, "frame_detector_v2.py")).read()
src = src.replace("for _, r in split.iterrows():", 'for _, r in split[split.set != "train"].iterrows():')
src = src.replace('tr_len = np.array([spec[f].shape[1] for f in files["train"]], float)', "")
exec(src[:src.index("# ---------------- training")])
torch.manual_seed(1); np.random.seed(1)
dev = "cuda"
full_split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv")); setmap = dict(zip(full_split.flac, full_split.set))

# ---------------- spectrogram windows
SRc, NFFTc, HOPc = 250000, 512, 128
fq = np.fft.rfftfreq(NFFTc, 1 / SRc); fs_ = (fq >= 15000) & (fq <= 120000); NFc = int(fs_.sum())

def windows(x, starts, ends, min_win, nt, pad):
    imgs = np.zeros((len(starts), NFc, nt), np.float16); tb = np.zeros((len(starts), 2), np.float32)
    for i, (s, e) in enumerate(zip(starts, ends)):
        win = max(min_win, e - s + pad); c = (s + e) / 2
        a, b = int((c - win / 2) * SRc), int((c + win / 2) * SRc)
        seg = np.zeros(b - a, np.float32); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
        _, _, S = stft(seg, fs=SRc, nperseg=NFFTc, noverlap=NFFTc - HOPc, boundary=None, padded=False)
        db = 20 * np.log10(np.abs(S[fs_]) + 1e-10); db -= np.median(db, axis=1, keepdims=True); db = np.clip(db, 0, 40) / 40
        db = zoom(db, (1, nt / db.shape[1]), order=1)[:, :nt]
        if db.shape[1] < nt: db = np.pad(db, ((0, 0), (0, nt - db.shape[1])))
        imgs[i] = db[::-1]; tb[i] = [(s - (c - win / 2)) / win, (e - (c - win / 2)) / win]
    return imgs, tb

def file_windows(df, **kw):
    I = np.zeros((len(df), NFc, kw["nt"]), np.float16); T = np.zeros((len(df), 2), np.float32)
    for f, idx in df.groupby("sound.files").groups.items():
        x, _ = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32"); pos = df.index.get_indexer(idx)
        I[pos], T[pos] = windows(x, df.loc[idx, "start"].values, df.loc[idx, "end"].values, **kw)
    return I, T

CALL_KW = dict(min_win=0.200, nt=256, pad=0.020)
SUB_KW = dict(min_win=0.100, nt=196, pad=0.010)

def make_batch(X, T, idx, augment, jitter):
    s = X[idx].float(); n = len(idx); nt = s.shape[2]
    cols = torch.arange(nt, device=dev).view(1, -1).float()
    t0_ = torch.from_numpy(T[idx, 0] * (nt - 1)).to(dev).view(-1, 1); t1_ = torch.from_numpy(T[idx, 1] * (nt - 1)).to(dev).view(-1, 1)
    if augment:
        t0_ = t0_ + torch.randint(-jitter, jitter + 1, (n, 1), device=dev); t1_ = t1_ + torch.randint(-jitter, jitter + 1, (n, 1), device=dev)
    m = ((cols >= t0_.floor()) & (cols <= t1_.ceil())).float().unsqueeze(1).expand(n, s.shape[1], nt)
    if augment:
        dt, df_ = np.random.randint(-6, 7), np.random.randint(-4, 5)
        s = torch.roll(s, (df_, dt), (1, 2)); m = torch.roll(m, dt, 2)
        s = s * (0.8 + 0.4 * torch.rand(n, 1, 1, device=dev))
    return (torch.stack([s, m, s], 1) - 0.3) / 0.3

@torch.no_grad()
def cnn_predict(net, X, T):
    net.eval(); out = []
    Xg = torch.from_numpy(X).to(dev)
    for i in range(0, len(X), 512):
        out.append(torch.softmax(net(make_batch(Xg, T, np.arange(i, min(i + 512, len(X))), False, 0)), 1).cpu().numpy())
    return np.concatenate(out)

def resnet(k):
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(net.fc.in_features, k); return net.to(dev)

# ---------------- 1. call CNN on manual calls
t0 = time.time()
calls_m = gt_calls(split.flac.tolist()).reset_index(drop=True); calls_m["set"] = calls_m["sound.files"].map(setmap)
LAB = sorted(calls_m.subtype.unique()); yc = torch.tensor(calls_m.subtype.map({l: i for i, l in enumerate(LAB)}).values, device=dev)
Ic, Tc = file_windows(calls_m, **CALL_KW)
print(f"call windows {len(calls_m)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
tr, va, te = [np.where(calls_m.set == s)[0] for s in ["train", "val", "test"]]
cnt = np.bincount(yc[tr].cpu().numpy(), minlength=len(LAB)); w = torch.tensor((cnt.max() / cnt) ** 0.5, device=dev, dtype=torch.float32)
net = resnet(len(LAB)); Xg = torch.from_numpy(Ic).to(dev)
EP, BS = 20, 64
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=EP * int(np.ceil(len(tr) / BS)))
lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); best, best_state = -1, None
for ep in range(EP):
    net.train(); perm = np.random.permutation(tr)
    for i in range(0, len(perm), BS):
        b = perm[i:i + BS]; loss = lossf(net(make_batch(Xg, Tc, b, True, 4)), yc[b])  # +-4 frames = +-2 ms (window >= 200 ms / 256)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    pv = cnn_predict(net, Ic[va], Tc[va]).argmax(1); yv = yc[va].cpu().numpy()
    score = accuracy_score(yv, pv) + balanced_accuracy_score(yv, pv)
    if score > best: best, best_state = score, {k: v.clone() for k, v in net.state_dict().items()}
    print(f"call cnn epoch {ep + 1} val acc {accuracy_score(yv, pv):.3f} bal.acc {balanced_accuracy_score(yv, pv):.3f}", flush=True)
net.load_state_dict(best_state); torch.save(best_state, os.path.expanduser("~/perch_work/det/call_cnn_v2.pt")); del Xg; torch.cuda.empty_cache()
pt = cnn_predict(net, Ic[te], Tc[te]).argmax(1); ytm = calls_m.subtype.values[te]
ref = {"call_cnn_manual_calls_test_acc": accuracy_score(ytm, np.array(LAB)[pt]), "call_cnn_manual_calls_test_balacc": balanced_accuracy_score(ytm, np.array(LAB)[pt])}
print(ref, flush=True)

# ---------------- 2. detected calls / sub-units in val and test
det = Net().to(dev); det.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/frame_detector_v2.pt")))
g = pd.read_csv(os.path.join(P, "output/frame_detector_v2/val_threshold_grid.csv"))
thr_a = g.sort_values("f1").thr_activity.iloc[-1]; thr_o = g[g.thr_activity == thr_a].sort_values("subtype_acc_matched").thr_onset.iloc[-1]
sub_net = resnet(3); sub_net.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/subunit_cnn_timemask_v2.pt")))

def decode_units(p):
    act = median_filter(p[0], 3) > thr_a
    d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 3; st, en = st[keep], en[keep]; calls = []
    for a, b in zip(st, en):
        if calls and a - calls[-1][1] < GAP_FR: calls[-1][1] = b
        else: calls.append([a, b])
    on = p[4]; peaks = (on > thr_o) & (on == maximum_filter1d(on, 7)); rows = []
    for k, (a, b) in enumerate(calls):
        bnd = [j for j in np.where(peaks[max(a - 2, 0):b - 2])[0] + max(a - 2, 0)]
        bnd = sorted(set([a] + [j for j in bnd if j - a >= 4])); bnd = [j for i, j in enumerate(bnd) if i == 0 or j - bnd[i - 1] >= 4]
        edges = bnd + [b]
        for i in range(len(bnd)):
            e0, e1 = edges[i], max(edges[i + 1], edges[i] + 1)
            rows.append(dict(call=k, call_start=frame_to_time(a) - HOP_S / 2, call_end=frame_to_time(b - 1) + HOP_S / 2,
                             start=frame_to_time(e0) - HOP_S / 2, end=frame_to_time(e1 - 1) + HOP_S / 2,
                             **{f"det_p_{c}": p[1 + j, e0:e1].mean() for j, c in enumerate(CLASSES)}))
    return pd.DataFrame(rows)

def detected(fl):
    u = pd.concat([decode_units(predict_file(det, f)).assign(**{"sound.files": f}) for f in fl], ignore_index=True)
    Iu, Tu = file_windows(u, **SUB_KW); pc = cnn_predict(sub_net, Iu, Tu)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pa = (pdt / pdt.sum(1, keepdims=True) + pc) / 2
    u["lab"] = np.array(CLASSES)[pa.argmax(1)]
    c = u.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), seq=("lab", "-".join)).reset_index()
    c["rule"] = c.seq.map(rule)
    Ik, Tk = file_windows(c, **CALL_KW); pk = cnn_predict(net, Ik, Tk)
    for j, l in enumerate(LAB): c[f"call_p_{l}"] = pk[:, j]
    return c

def fuse(c, w):
    P_ = c[[f"call_p_{l}" for l in LAB]].values; R = np.stack([(c.rule == l).values for l in LAB], 1).astype(float)
    return np.array(LAB)[(w * P_ + (1 - w) * R).argmax(1)]

def score(c, fl, pred_col):
    gt = gt_calls(fl).reset_index(drop=True); m = match(c, gt)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
    ps, ys = c.loc[ip, pred_col].values, gt.loc[ig, "subtype"].values
    r = {"recall": len(m) / len(gt), "precision": len(m) / len(c), "subtype_acc_matched": accuracy_score(ys, ps),
         "subtype_balacc_matched": balanced_accuracy_score(ys, ps), "subtype_kappa_matched": cohen_kappa_score(ys, ps),
         "detected_and_correct_subtype": np.sum(ys == ps) / len(gt)}
    per = {l: np.sum((ys == l) & (ps == l)) / np.sum(gt.subtype == l) for l in LAB}
    return r, per

cv = detected(files["val"]); ws = np.round(np.arange(0, 1.01, 0.1), 1); vs = []
for w_ in ws:
    cv["fused"] = fuse(cv, w_); r, _ = score(cv, files["val"], "fused"); vs.append(r["subtype_acc_matched"] + r["subtype_balacc_matched"])
w_best = ws[int(np.argmax(vs))]; print("fusion weight (val):", w_best, flush=True)

ct = detected(files["test"])
ct["call_cnn"] = np.array(LAB)[ct[[f"call_p_{l}" for l in LAB]].values.argmax(1)]; ct["fused"] = fuse(ct, w_best)
rows, pers = [], {}
for name, col in [("sequence_rule (detector+subunit CNN)", "rule"), ("call_cnn", "call_cnn"), (f"fusion w={w_best}", "fused")]:
    r, per = score(ct, files["test"], col); r = {"method": name, **r}; rows.append(r); pers[name] = per
res = pd.DataFrame(rows); print(res.round(3).to_string(index=False))
per = pd.DataFrame(pers); print(per.round(2).to_string())
res.round(4).to_csv(os.path.join(out_dir, "summary_call_cnn_combo.csv"), index=False)
per.round(3).to_csv(os.path.join(out_dir, "per_subtype_detected_and_correct.csv"))
pd.Series({**ref, "fusion_weight": w_best}).to_csv(os.path.join(out_dir, "reference.csv"), header=["value"])
ct.to_csv(os.path.join(out_dir, "test_detected_calls.csv"), index=False)
