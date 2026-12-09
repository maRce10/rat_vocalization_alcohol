"""Box-mask sub-unit CNN (time x frequency mask), trained on manual sub-units of the training sessions;
applied to YOLO-2 boxes inside the detected calls of val + test. Writes yolo2_units_val_test.pkl."""
import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_lib import *
load(globals(), ())
import torch, torch.nn as nn
dev = "cuda"
man = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"),
                  usecols=["sound.files", "start", "end", "bottom.freq", "top.freq", "subtype.label"])
man = man[man["sound.files"].isin(split.flac)].reset_index(drop=True); man["set"] = man["sound.files"].map(dict(zip(split.flac, split.set)))
FQ = np.fft.rfftfreq(NFFTc, 1 / SRc)[fs_][::-1] / 1000   # kHz per row (top = high)
def fmask_rows(lo, hi):  # boolean rows inside [lo, hi] kHz
    return (FQ >= lo) & (FQ <= hi)
wc = os.path.join(V3, "manual_windows.pkl")
_, Im, Tm, *_ = pickle.load(open(wc, "rb"))  # same order as su in frame_detector_v2 (sorted by file, start)
su_sorted = su.reset_index(drop=True)
key = lambda d: list(zip(d["sound.files"], d.start.round(6)))
pos = dict(zip(key(su_sorted), range(len(su_sorted))))
idx = np.array([pos.get(k, -1) for k in key(man)]); man = man[idx >= 0].reset_index(drop=True); idx = idx[idx >= 0]
Im, Tm = Im[idx], Tm[idx]
FB = np.stack([man["bottom.freq"].values, man["top.freq"].values], 1).astype(np.float32)

def make_batch_box(X, T, FBb, ids, augment):
    s = X[ids].float(); n = len(ids); nt = s.shape[2]; nf = s.shape[1]
    cols = torch.arange(nt, device=dev).view(1, -1).float(); rows_ = torch.from_numpy(FQ.copy()).to(dev).float().view(1, -1)
    t0_ = torch.from_numpy(T[ids, 0] * (nt - 1)).to(dev).view(-1, 1); t1_ = torch.from_numpy(T[ids, 1] * (nt - 1)).to(dev).view(-1, 1)
    f0 = torch.from_numpy(FBb[ids, 0]).to(dev).view(-1, 1); f1 = torch.from_numpy(FBb[ids, 1]).to(dev).view(-1, 1)
    if augment:
        t0_ = t0_ + torch.randint(-3, 4, (n, 1), device=dev); t1_ = t1_ + torch.randint(-3, 4, (n, 1), device=dev)
        f0 = f0 + torch.empty(n, 1, device=dev).uniform_(-2, 2); f1 = f1 + torch.empty(n, 1, device=dev).uniform_(-2, 2)
    mt = ((cols >= t0_.floor()) & (cols <= t1_.ceil())).float(); mf = ((rows_ >= f0) & (rows_ <= f1)).float()
    m = mf.unsqueeze(2) * mt.unsqueeze(1)
    if augment:
        dt, df_ = np.random.randint(-6, 7), np.random.randint(-4, 5)
        s = torch.roll(s, (df_, dt), (1, 2)); m = torch.roll(m, (df_, dt), (1, 2)); s = s * (0.8 + 0.4 * torch.rand(n, 1, 1, device=dev))
    return (torch.stack([s, m, s], 1) - 0.3) / 0.3

@torch.no_grad()
def predict_box(net, X, T, FBb):
    net.eval(); Xg = torch.from_numpy(X).to(dev); out = []
    for i in range(0, len(X), 512):
        out.append(torch.softmax(net(make_batch_box(Xg, T, FBb, np.arange(i, min(i + 512, len(X))), False)), 1).cpu().numpy())
    return np.concatenate(out)

wpath = os.path.join(V3, "boxcnn.pt"); y = man["subtype.label"].map({c: i for i, c in enumerate(CLASSES)}).values
tr, va, te = [np.where(man.set == s)[0] for s in ["train", "val", "test"]]
net = resnet(3)
if os.path.exists(wpath): net.load_state_dict(torch.load(wpath))
else:
    torch.manual_seed(5); np.random.seed(5); Xg = torch.from_numpy(Im).to(dev); yg = torch.tensor(y, device=dev)
    EP, BS = 15, 128; opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=EP * int(np.ceil(len(tr) / BS)))
    lf = nn.CrossEntropyLoss(label_smoothing=0.05); best, state = -1, None
    for ep in range(EP):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]; loss = lf(net(make_batch_box(Xg, Tm, FB, b, True)), yg[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        acc = (predict_box(net, Im[va], Tm[va], FB[va]).argmax(1) == y[va]).mean()
        if acc > best: best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
        print(f"box cnn epoch {ep + 1} val acc {acc:.3f}", flush=True)
    net.load_state_dict(state); torch.save(state, wpath); del Xg; torch.cuda.empty_cache()
acc_te = (predict_box(net, Im[te], Tm[te], FB[te]).argmax(1) == y[te]).mean()
print(f"box-mask CNN, manual boxes, test sessions: sub-unit acc {acc_te:.3f}", flush=True)

# apply to YOLO-2 boxes (all boxes with conf >= 0.05; the threshold is chosen later on val)
YB = pickle.load(open(os.path.join(V3, "yolo2_boxes_val_test.pkl"), "rb")); outu = {}
for f, b in YB.items():
    b = b.reset_index(drop=True)
    if len(b) == 0: outu[f] = b; continue
    x, _ = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32")
    I, Tb = windows(x, b.start.values, b.end.values, **SUB_KW)
    p = predict_box(net, I, Tb, np.stack([b["bottom.freq"].values, b["top.freq"].values], 1).astype(np.float32))
    for j, c in enumerate(CLASSES): b[f"box_p_{c}"] = p[:, j]
    outu[f] = b
pickle.dump({"units": outu, "acc_manual_test": acc_te}, open(os.path.join(V3, "yolo2_units_val_test.pkl"), "wb"))
print("boxcnn done", flush=True)
