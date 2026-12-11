"""v7: ideas aimed at the main source of error (type of the pieces, above all flat vs trill), evaluated on calls DETECTED by the program
(same 3 session folds and 0.7/0.3 sequence rule as v6_detected.py; the test recordings are not read).
Name of a version = parts joined with "_":
  full    branch with the whole band (15-120 kHz), window of at least 100 ms
  crop    branch with a 50-kHz band around the call and a window of at least 60 ms (DeepSqueak crops the call in frequency too)
  cropmr  as crop, with three spectrogram windows (1, 2 and 4 ms) as channels
  aux     extra outputs in training: which piece types the call has and how many pieces
  det     training also with the limits given by the detector (same manual label)
  soft    self-distillation (BirdNET / Perch): half of the target comes from models of the same training set that did not see that call
  eff     EfficientNetV2-S instead of ResNet-18
All versions train with the stronger augmentation. Usage: python v7_overnight.py version ..."""
import os, sys
VERS = sys.argv[1:]; sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v6_detected import *
import zlib
OV = os.path.join(P, "output/v7_overnight"); os.makedirs(OV, exist_ok=True); BAND = 50000

def crops(CC, ffts, min_win=0.060, pad=0.010):
    X = torch.zeros((len(CC), len(ffts), NF, NT), dtype=torch.float16); T = np.zeros((len(CC), 2), np.float32)
    for f, ix in CC.groupby("file").groups.items():
        x = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32")[0]; x = torch.from_numpy(x if x.ndim == 1 else x[:, 0]).to(dev)
        for i in ix:
            s, e = CC.start[i], CC.end[i]; win = max(min_win, e - s + pad); c = (s + e) / 2
            a, b = int((c - win / 2) * SR), int((c + win / 2) * SR); seg = torch.zeros(b - a, device=dev); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
            fc = None
            for k, n in enumerate(ffts):
                w = torch.hann_window(n, device=dev); S = torch.stft(seg, n, 64, window=w, center=True, pad_mode="constant", return_complex=True).abs() / w.sum()
                d = 20 * torch.log10(S + 1e-10); d = (d - d.median(1, keepdim=True).values).clamp(0, 40) / 40; fr = torch.arange(n // 2 + 1, device=dev) * SR / n
                if fc is None:                                              # centre: energy-weighted median of the peak frequency inside the call
                    n_ = 512; w_ = torch.hann_window(n_, device=dev); q = torch.stft(seg, n_, 64, window=w_, center=True, pad_mode="constant", return_complex=True).abs()
                    fq = torch.arange(n_ // 2 + 1, device=dev) * SR / n_; ok = (fq >= 30000) & (fq <= 115000); z = 20 * torch.log10(q[ok] + 1e-10); z = (z - z.median(1, keepdim=True).values).clamp(0, 40)
                    t0 = int((s - (c - win / 2)) * SR / 64); t1 = max(int((e - (c - win / 2)) * SR / 64), t0 + 1); m, j = z[:, t0:t1 + 1].max(0); o = torch.argsort(fq[ok][j]); cw = torch.cumsum((m ** 2)[o], 0)
                    fc = float(fq[ok][j][o][int(torch.searchsorted(cw, cw[-1] / 2).clamp(max=len(o) - 1))]); fc = min(max(fc, 15000 + BAND / 2), 120000 - BAND / 2)
                r = (fr >= fc - BAND / 2) & (fr <= fc + BAND / 2); X[i, k] = F.interpolate(d[r][None, None], (NF, NT), mode="bilinear", align_corners=False)[0, 0].cpu()
            T[i] = (s - (c - win / 2)) / win, (e - (c - win / 2)) / win
    return X, T

AUG = pd.concat([C[["file", "start", "end", "seq", "subtype", "session"]].assign(src=np.arange(len(C)), kind="manual"),
                 D[D["gt"] >= 0].assign(src=lambda d: d["gt"], kind="det")[["file", "start", "end", "src", "kind"]]], ignore_index=True)
AUG["y"] = Y[AUG.src.values]; AUG["file"] = C.file.values[AUG.src.values]; nM = len(C)
PIECES = np.stack([[("complex" in s.split("-")), ("flat" in s.split("-")), ("trill" in s.split("-"))] for s in C.seq]).astype(np.float32); NP = np.clip(C.seq.str.count("-").values, 0, 3)
CACHE = {}
def view(kind):
    if kind not in CACHE:
        fn = (lambda Z: images(min_win=0.100, pad=0.010, C=Z)) if kind == "full" else (lambda Z: crops(Z, (256, 512, 1024) if kind == "cropmr" else (512,)))
        fp = os.path.expanduser(f"~/perch_work/v7_{kind}.pt")
        if not os.path.exists(fp): t = time.time(); a, ta = fn(AUG); d, td = fn(D); torch.save((a, ta, d, td), fp); print("images", kind, f"{(time.time() - t) / 60:.1f} min", flush=True)
        a, ta, d, td = torch.load(fp, weights_only=False); CACHE[kind] = (a.to(dev), ta, d.to(dev), td)
    return CACHE[kind]

class Multi(nn.Module):
    def __init__(self, chans, arch, aux):
        super().__init__(); self.n = nn.ModuleList([Net(c, arch) for c in chans]); d = 512 if arch == "resnet" else 1280
        for m in self.n:
            if arch == "resnet": m.b.fc = nn.Identity()
            else: m.b.classifier = nn.Identity()
        self.drop = nn.Dropout(0.2); self.out = nn.Linear(d * len(chans), len(LAB)); self.aux = nn.Linear(d * len(chans), 7) if aux else None
    def forward(self, v):
        h = self.drop(torch.cat([m(s, t) for m, (s, t) in zip(self.n, v)], 1)); return self.out(h), (self.aux(h) if self.aux is not None else None)

def fit7(parts, tr, seed_, soft=None, ep_=EP):
    """tr: rows of AUG; soft: teacher probabilities per row of C"""
    torch.manual_seed(seed_); rng = np.random.default_rng(seed_); V = [view(p) for p in parts if p in ("full", "crop", "cropmr")]; aux = "aux" in parts; arch = "effnet" if "eff" in parts else "resnet"
    net = Multi([v[0].shape[1] for v in V], arch, aux).to(dev); y = AUG.y.values; src = AUG.src.values; yg = torch.tensor(y, device=dev)
    cnt = np.bincount(y[tr], minlength=len(LAB)); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32)
    pg, ng = torch.tensor(PIECES, device=dev), torch.tensor(NP, device=dev); sg = None if soft is None else torch.tensor(soft, device=dev)
    lr = 5e-4; opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); nb = len(tr) // BS; sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=ep_ * nb)
    for ep in range(ep_):
        net.train(); perm = rng.permutation(tr)
        for i in range(nb):
            b = perm[i * BS:(i + 1) * BS]; v = [batch(x[0], x[1], b, "strong", rng, False) for x in V]; q = src[b]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, a = net(v); tg = F.one_hot(yg[b], len(LAB)).float() * 0.95 + 0.05 / len(LAB)
                if sg is not None: tg = 0.5 * tg + 0.5 * sg[q]
                ww = w[yg[b]]; loss = (-(tg * F.log_softmax(z.float(), 1)).sum(1) * ww).sum() / ww.sum()
                if aux: loss = loss + 0.3 * F.binary_cross_entropy_with_logits(a[:, :3].float(), pg[q]) + 0.2 * F.cross_entropy(a[:, 3:].float(), ng[q])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()

def pred7(net, parts, idx, det):
    V = [view(p) for p in parts if p in ("full", "crop", "cropmr")]; O = np.zeros((len(idx), len(LAB)), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 256): b = idx[i:i + 256]; O[i:i + 256] = torch.softmax(net([batch(v[2], v[3], b, False, None, False) if det else batch(v[0], v[1], b, False, None, False) for v in V])[0].float(), 1).cpu().numpy()
    return O

if __name__ == "__main__":
    sess = C.session.values
    for name in VERS:
        parts = name.split("_"); t_ = time.time(); Os = []
        for seed in (0, 1):
            fo = f"{OV}/{name}_s{seed}.npy"
            if not os.path.exists(fo):
                O = np.zeros((len(D), len(LAB)), np.float32)
                for k in range(3):
                    h = AUG.file.isin(hold[k]).values; use = ~h & ((AUG.kind == "manual").values | ("det" in parts)); tr = np.where(use)[0]; s_ = 2000 + 100 * seed + k; soft = None
                    if "soft" in parts:                                      # teachers: 3 inner folds by session, only with the training sessions
                        soft = np.zeros((len(C), len(LAB)), np.float32); us = np.array(sorted(set(sess[AUG.src.values[tr]]))); g_ = dict(zip(np.random.default_rng(s_).permutation(us), np.arange(len(us)) % 3)); gi = np.array([g_.get(x, -1) for x in sess])
                        for j in range(3):
                            t = fit7([p for p in parts if p != "soft"], tr[gi[AUG.src.values[tr]] != j], s_ + 10 * (j + 1)); q = np.where(gi == j)[0]; soft[q] = pred7(t, parts, q, False); del t
                    net = fit7(parts, tr, s_, soft); te = np.where(D.fold == k)[0]; O[te] = pred7(net, parts, te, True); del net
                np.save(fo, O)
            Os.append(np.load(fo)); print(f"{name} s{seed}: classifier {score(Os[-1], 1.0)}   with rule {score(Os[-1], 0.7)}  ({(time.time() - t_) / 60:.1f} min)", flush=True)
        print(f"{name} mean of 2: with rule {score(np.mean(Os, 0), 0.7)}", flush=True)
        torch.cuda.empty_cache()
