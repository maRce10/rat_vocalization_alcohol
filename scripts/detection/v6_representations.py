"""v6: do the spectrograms / training tricks of DeepSqueak, BirdNET and Perch improve the subtype of 50-kHz calls?
The call classifier (ResNet-18 on the whole call, limits given by people) is retrained changing ONE thing at a time.
Only the 60 train + val recordings are used: 5-fold cross-validation with whole recording sessions left out, 2 seeds.
The test recordings are never read. Same schedule for every version (20 epochs, final weights, no epoch selection).

Versions
  base        STFT 512 (2 ms) / hop 128, dB minus the row median, 0-40 dB, window of at least 200 ms, time mask  (= SqueakID)
  fft256 / fft1024   shorter window (better in time, DeepSqueak focus) / longer window (better in frequency)
  multires    the three windows as three channels (idea of BirdNET's two spectrograms) + time mask
  zoom        window of at least 100 ms: the call fills more of the image
  stretch     image = call + 25 % at each side, always stretched to the same width (DeepSqueak classifier)
  db80        0-80 dB without subtracting the background (plain log spectrogram, as Perch / BirdNET)
  pcen        per-channel energy normalization instead of dB
  learned     magnitude ^ learned exponent (BirdNET nonlinear scaling)
  augment     random stretch in time and frequency, noise, hidden bands (DeepSqueak + SpecAugment)
  mixup       mixtures of two calls with mixed labels (Perch / BirdNET)
  balanced    classes sampled more evenly (BootSnap) instead of weights in the loss
  effnet      EfficientNetV2-S (BirdNET 3) instead of ResNet-18
Second round (after Kahl et al. 2021, BirdNET: real background noise is their best augmentation; short windows help)
  zoom60      window of at least 60 ms
  noise       real background from the training recordings added to the calls (chunks without calls)
  zoom_noise, zoom_augment, zoom_all   combinations with zoom (all = noise + augment)
  zoom_fft256 zoom + 1-ms spectrogram window, hop 64
  zoom_effnet, zoom_augment_effnet   zoom with the larger network
Usage: python v6_representations.py [version ...]   ->  output/v6_representations/{version}_s{seed}.npy (out-of-fold probabilities)"""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision, soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from det_common import P, AUDIO_DIR
OUT = os.path.join(P, "output/v6_representations"); os.makedirs(OUT, exist_ok=True)
dev, SR, NT, NF = "cuda", 250000, 256, 215
EP, BS = 20, 64

split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv")); split = split[(split.n > 0) & split.set.isin(["train", "val"])]
su = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"),
                 usecols=["sound.files", "start", "end", "call_id"])
lab = pd.read_csv(os.path.join(P, "data/processed/call_level_features.csv"), usecols=["call_id", "subtype"])
su = su[su["sound.files"].isin(split.flac)].merge(lab, on="call_id")
g = su.groupby("call_id"); C = pd.DataFrame({"file": g["sound.files"].first(), "start": g.start.min(), "end": g.end.max(), "subtype": g.subtype.first()}).reset_index()
C["subtype"] = C.subtype.str.replace("[- ]", ".", regex=True); C["session"] = C.file.map(dict(zip(split.flac, split.session)))
LAB = sorted(C.subtype.unique()); Y = C.subtype.map({l: i for i, l in enumerate(LAB)}).values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=7).split(C, Y, C.session))

def stft_mag(seg, n, hop=128):
    w = torch.hann_window(n, device=dev); S = torch.stft(seg, n, hop, window=w, center=True, pad_mode="constant", return_complex=True).abs() / w.sum()
    f = torch.arange(n // 2 + 1, device=dev) * SR / n; S = S[(f >= 15000) & (f <= 120000)]
    return S

def to_image(S, kind):
    if kind in ("db", "db80"):
        d = 20 * torch.log10(S + 1e-10)
        if kind == "db": d = (d - d.median(1, keepdim=True).values).clamp(0, 40) / 40
        else: d = (d - d.max() + 80).clamp(0, 80) / 80
    elif kind == "pcen":                                                    # background = row median (the windows are too short for a running average)
        E = S; M = E.median(1, keepdim=True).values; d = (E / (1e-8 + M) ** 0.98 + 2.0) ** 0.5 - 2.0 ** 0.5; d = (d / 6).clamp(0, 2)
    elif kind == "mag": d = S / S.max()
    return F.interpolate(d[None, None], (NF, NT), mode="bilinear", align_corners=False)[0, 0]

def images(ffts=(512,), kind="db", min_win=0.200, pad=0.020, rel_pad=None, hop=128, C=C):
    X = torch.zeros((len(C), len(ffts), NF, NT), dtype=torch.float16 if kind != "mag" else torch.float32); T = np.zeros((len(C), 2), np.float32)
    for f, ix in C.groupby("file").groups.items():
        x = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32")[0]; x = torch.from_numpy(x if x.ndim == 1 else x[:, 0]).to(dev)
        for i in ix:
            s, e = C.start[i], C.end[i]; win = (e - s) * (1 + 2 * rel_pad) if rel_pad else max(min_win, e - s + pad); c = (s + e) / 2
            a, b = int((c - win / 2) * SR), int((c + win / 2) * SR); seg = torch.zeros(b - a, device=dev); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
            for k, n in enumerate(ffts): X[i, k] = to_image(stft_mag(seg, n, hop), kind).cpu()
            T[i] = (s - (c - win / 2)) / win, (e - (c - win / 2)) / win
    return X, T

def background(n_file=60, length=0.3):
    """Random chunks without calls (at least 20 ms from any call), n_file per recording."""
    rg = np.random.default_rng(1); o = []
    for f, d in C.groupby("file"):
        dur = sf.info(os.path.join(AUDIO_DIR, f)).duration; a, b = d.start.values - 0.02, d.end.values + 0.02; k = t = 0
        while k < n_file and t < 5000:
            t += 1; s = rg.uniform(0, dur - length)
            if not np.any((a < s + length) & (b > s)): o.append((f, s, s + length, d.session.iloc[0])); k += 1
    return pd.DataFrame(o, columns=["file", "start", "end", "session"])

def add_noise(s, N, pool, rng):
    """Adds background energy (dB above the row median) to half of the calls, with random gain, shift and mirror."""
    n = len(s); z = N[rng.choice(pool, n)].float(); z = torch.roll(z, int(rng.integers(NT)), 3)
    if rng.random() < 0.5: z = z.flip(3)
    g = torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 12)                # 0 to +12 dB
    pw = 10 ** (s * 4) + 10 ** ((z * 40 + g) / 10) - 1; m = (10 * torch.log10(pw.clamp_min(1)) / 40)
    m = (m - m.median(3, keepdim=True).values).clamp(0, 1)                 # background subtracted again, as in a real recording
    use = torch.rand(n, 1, 1, 1, device=dev) < 0.5; return torch.where(use, m, s)

class Net(nn.Module):
    def __init__(self, n_spec, arch="resnet", learned=False):
        super().__init__(); self.learned = learned; self.n_spec = n_spec; nin = 3 if n_spec == 1 else n_spec + 1
        if arch == "resnet":
            self.b = torchvision.models.resnet18(weights="IMAGENET1K_V1"); self.b.fc = nn.Linear(512, len(LAB))
            if nin != 3:
                w = self.b.conv1.weight.data; self.b.conv1 = nn.Conv2d(nin, 64, 7, 2, 3, bias=False); self.b.conv1.weight.data = w.mean(1, keepdim=True).repeat(1, nin, 1, 1) * 3 / nin
        else:
            self.b = torchvision.models.efficientnet_v2_s(weights="IMAGENET1K_V1"); self.b.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(LAB)))
        if learned: self.a = nn.Parameter(torch.tensor(-1.0))              # exponent = sigmoid(a); starts at 0.27
    def forward(self, s, m):
        if self.learned: s = s.clamp_min(1e-7) ** torch.sigmoid(self.a)
        x = torch.cat([s, m, s], 1) if self.n_spec == 1 else torch.cat([s, m], 1)
        return self.b((x - 0.3) / 0.3)

def batch(X, T, idx, aug, rng, learned):
    s = X[idx].float(); n = len(idx); cols = torch.arange(NT, device=dev).view(1, -1).float()
    t0 = torch.from_numpy(T[idx, 0] * (NT - 1)).to(dev).view(-1, 1); t1 = torch.from_numpy(T[idx, 1] * (NT - 1)).to(dev).view(-1, 1)
    if aug: t0 = t0 + torch.randint(-4, 5, (n, 1), device=dev); t1 = t1 + torch.randint(-4, 5, (n, 1), device=dev)
    m = ((cols >= t0.floor()) & (cols <= t1.ceil())).float()[:, None, None].expand(n, 1, NF, NT)
    if aug:
        dt, df = int(rng.integers(-6, 7)), int(rng.integers(-4, 5)); s = torch.roll(s, (df, dt), (2, 3)); m = torch.roll(m, dt, 3)
        if not learned: s = s * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=dev))
    if aug == "strong":
        th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = 0.85 + 0.3 * torch.rand(n, device=dev); th[:, 1, 1] = 0.94 + 0.12 * torch.rand(n, device=dev)
        x = F.grid_sample(torch.cat([s, m], 1), F.affine_grid(th, (n, s.shape[1] + 1, NF, NT), align_corners=False), align_corners=False); s, m = x[:, :-1], (x[:, -1:] > 0.5).float()
        s = s + torch.randn_like(s) * 0.08 * torch.rand(n, 1, 1, 1, device=dev); keep = torch.ones(n, 1, NF, NT, device=dev)
        for i in range(n):
            a = int(rng.integers(0, NF - 15)); keep[i, :, a:a + int(rng.integers(0, 15))] = 0; b = int(rng.integers(0, NT - 8)); keep[i, :, :, b:b + int(rng.integers(0, 8))] = 0
        s = (s * keep).clamp(0, 1)
    return s, m

IM = {"fft256": dict(ffts=(256,)), "fft1024": dict(ffts=(1024,)), "multires": dict(ffts=(256, 512, 1024)), "zoom": dict(min_win=0.100, pad=0.010), "stretch": dict(rel_pad=0.25),
      "db80": dict(kind="db80"), "pcen": dict(kind="pcen"), "learned": dict(kind="mag"), "zoom60": dict(min_win=0.060, pad=0.010), "zoom_fft256": dict(ffts=(256,), min_win=0.100, pad=0.010, hop=64)}
for v in ("zoom_noise", "zoom_augment", "zoom_all", "zoom_effnet", "zoom_augment_effnet"): IM[v] = IM["zoom"]
def prepare(name):
    """Images of the calls of C (and background chunks, if the version uses them)."""
    X, T = images(**IM.get(name, {})); B = N = None
    if name in ("noise", "zoom_noise", "zoom_all"):
        B = background(); B["end"] = B.start + (0.2 if name == "noise" else 0.1); N = images(min_win=0.05, pad=0.0, C=B)[0].to(dev)
    return X.to(dev), T, B, N

def fit(name, X, T, B, N, tr, held_sessions, seed_):
    """Trains one classifier on the rows tr of C; nothing of held_sessions is used."""
    strong = name in ("augment", "zoom_augment", "zoom_all", "zoom_augment_effnet")
    torch.manual_seed(seed_); rng = np.random.default_rng(seed_)
    if N is not None: pool = np.where(~B.session.isin(held_sessions))[0]
    net = Net(X.shape[1], "effnet" if "effnet" in name else "resnet", name == "learned").to(dev); yg = torch.tensor(Y, device=dev)
    cnt = np.bincount(Y[tr], minlength=len(LAB)); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32)
    if name == "balanced": ps = w.cpu().numpy()[Y[tr]]; ps = ps / ps.sum(); w = None
    lr = 5e-4; opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); nb = int(np.ceil(len(tr) / BS)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=EP * nb)
    lf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    for ep in range(EP):
        net.train(); perm = rng.choice(tr, len(tr), p=ps) if name == "balanced" else rng.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            if len(b) < 2: sch.step(); continue
            s, m = batch(X, T, b, "strong" if strong else True, rng, name == "learned")
            if N is not None: s = add_noise(s, N, pool, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "mixup" and rng.random() < 0.5:
                    l = float(rng.beta(0.4, 0.4)); p = torch.randperm(len(b), device=dev); z = net(l * s + (1 - l) * s[p], l * m + (1 - l) * m[p]); y = yg[b]; loss = l * lf(z, y) + (1 - l) * lf(z, y[p])
                else: loss = lf(net(s, m), yg[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()

def predict(net, X, T, te, name):
    O = np.zeros((len(te), len(LAB)), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(te), 256): O[i:i + 256] = torch.softmax(net(*batch(X, T, te[i:i + 256], False, None, name == "learned")).float(), 1).cpu().numpy()
    return O

def run(name, seeds=(0, 1)):
    todo = [s for s in seeds if not os.path.exists(f"{OUT}/{name}_s{s}.npy")]
    if not todo: return
    t_ = time.time(); X, T, B, N = prepare(name); ti = time.time() - t_
    for seed in todo:
        O = np.zeros((len(C), len(LAB)), np.float32)
        for k, (tr, te) in enumerate(FOLDS):
            net = fit(name, X, T, B, N, tr, C.session.values[te], 100 * seed + k); O[te] = predict(net, X, T, te, name)
        np.save(f"{OUT}/{name}_s{seed}.npy", O); p = O.argmax(1)
        print(f"{name} s{seed}: accuracy {accuracy_score(Y, p):.4f}  balanced {balanced_accuracy_score(Y, p):.4f}  kappa {cohen_kappa_score(Y, p):.4f}  macro-F1 {f1_score(Y, p, average='macro'):.4f}"
              f"  ({(time.time() - t_) / 60:.1f} min, images {ti:.0f} s)", flush=True)
    del X; torch.cuda.empty_cache()

if __name__ == "__main__":
    C.assign(y=Y).to_csv(f"{OUT}/calls.csv", index=False)
    print(len(C), "calls,", C.file.nunique(), "recordings,", C.session.nunique(), "sessions;", dict(C.subtype.value_counts()), flush=True)
    for v in sys.argv[1:] or ["base", "multires", "stretch", "zoom", "fft256", "fft1024", "augment", "mixup", "pcen", "learned", "db80", "balanced", "effnet"]: run(v)
