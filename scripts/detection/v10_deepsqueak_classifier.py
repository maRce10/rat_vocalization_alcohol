"""DeepSqueak's call classifier rebuilt in PyTorch from Coffey et al. 2019 (Supplementary Table 4; 3.2 ms window, 2.8 ms overlap), trained and
tested on the same calls, sessions and folds as v6_detected.py. It is a reconstruction, not the MATLAB program: DeepSqueak gets the limits in time from
our detector; the limits in frequency (DeepSqueak's box) are estimated here from the contour of the call. Test recordings are not read.
Versions: paper (200 x 100 image), paper_t (100 x 200), paper_aug (as paper, with our augmentation and class weights)."""
import os, sys
sys.argv = ["x"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v6_detected import *
OV = os.path.join(P, "output/v10_deepsqueak"); os.makedirs(OV, exist_ok=True); n, hop = 800, 100

def box_images(Z):
    X = torch.zeros((len(Z), 1, 200, 200)); fq = torch.arange(n // 2 + 1, device=dev) * SR / n; w = torch.hann_window(n, device=dev)
    for f, ix in Z.groupby("file").groups.items():
        x = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32", always_2d=True)[0][:, 0]; x = torch.from_numpy(x).to(dev)
        for i in ix:
            a, b = int(Z.start[i] * SR), int(Z.end[i] * SR); pad = 12500; seg = torch.zeros(b - a + 2 * pad, device=dev); lo, hi = max(a - pad, 0), min(b + pad, len(x)); seg[lo - a + pad:hi - a + pad] = x[lo:hi]
            S = torch.stft(seg, n, hop, window=w, center=True, pad_mode="constant", return_complex=True).abs(); d = 20 * torch.log10(S + 1e-10); d = (d - d.median(1, keepdim=True).values).clamp(0, 40)
            d = d[:, pad // hop:(pad + b - a) // hop + 1]; ok = (fq >= 30000) & (fq <= 115000); m, j = d[ok].max(0); pk = fq[ok][j][m > 15]; pk = pk if len(pk) >= 5 else fq[ok][j]
            q = torch.quantile(pk, torch.tensor([.03, .97], device=dev)); l, h = float(q[0]) - 5000, float(q[1]) + 5000; r = (fq >= l) & (fq <= h)
            X[i] = F.interpolate(d[r][None, None] / 40, (200, 200), mode="bilinear", align_corners=False)[0].cpu()
    return X

def cnn():
    c = lambda i, o, k, s: nn.Conv2d(i, o, k, s, tuple(x // 2 for x in k) if isinstance(k, tuple) else k // 2)
    return nn.Sequential(c(1, 8, (5, 3), 2), nn.BatchNorm2d(8), c(8, 8, 5, 1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d((3, 2), (2, 1)), c(8, 16, 5, 2), nn.BatchNorm2d(16), c(16, 20, 5, 2), nn.BatchNorm2d(20), nn.ReLU(),
                         nn.MaxPool2d(2, 2), c(20, 32, 5, 2), nn.BatchNorm2d(32), c(32, 40, 5, 2), nn.BatchNorm2d(40), nn.ReLU(), nn.Flatten(), nn.LazyLinear(64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, len(LAB))).to(dev)

def train(X, tr, name, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = cnn(); net(X[:4]); y = torch.tensor(Y, device=dev); ep_ = 40; nb = len(tr) // BS
    cnt = np.bincount(Y[tr], minlength=len(LAB)); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32) if "aug" in name else None
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep_ * nb)
    for ep in range(ep_):
        net.train(); p = rng.permutation(tr)
        for i in range(nb):
            b = p[i * BS:(i + 1) * BS]; x = X[b]; k = len(b); th = torch.zeros(k, 2, 3, device=dev); r = lambda a: 1 + a * (2 * torch.rand(k, device=dev) - 1)
            th[:, 0, 0] = r(.1); th[:, 1, 1] = r(.1); th[:, 0, 2] = r(.05) - 1; th[:, 1, 2] = r(.05) - 1; x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False) * r(.2).view(-1, 1, 1, 1)
            if "aug" in name: x = (x + torch.randn_like(x) * 0.08 * torch.rand(k, 1, 1, 1, device=dev)).clamp(0, 1)
            loss = F.cross_entropy(net(x), y[b], weight=w, label_smoothing=0.05 if "aug" in name else 0); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()

fp = os.path.expanduser("~/perch_work/v10_images.pt")
if not os.path.exists(fp): torch.save((box_images(C).half(), box_images(D).half()), fp)
Z, ZD = (x.float() for x in torch.load(fp))
for name in ("paper", "paper_t", "paper_aug"):
    sz = (100, 200) if "_t" in name else (200, 100); X = F.interpolate(Z, sz, mode="area").to(dev); XD = F.interpolate(ZD, sz, mode="area").to(dev); Os = []
    for seed in (0, 1):
        O = np.zeros((len(D), len(LAB)), np.float32)
        for k in range(3):
            net = train(X, np.where(~C.file.isin(hold[k]).values)[0], name, 3000 + 100 * seed + k); te = np.where(D.fold == k)[0]
            with torch.no_grad(): O[te] = torch.cat([torch.softmax(net(XD[te[i:i + 256]]), 1) for i in range(0, len(te), 256)]).cpu().numpy()
        np.save(f"{OV}/{name}_s{seed}.npy", O); Os.append(O); print(f"{name} s{seed}: classifier {score(O, 1.0)}   with our rule {score(O, 0.7)}", flush=True)
print("params", sum(p.numel() for p in net.parameters()))
