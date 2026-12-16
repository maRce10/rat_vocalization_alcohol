"""v14, step 2 of the denoising plan: call counters (light detector of SqueakID) with and without help against the noise of rats
moving on the substrate, compared by 3-fold cross-validation on the TRAINING recordings of the curated set (test recordings not
read; recordings with no annotated calls left out). Folds: set 1 by session, set 2 and no-bedding by recording (no sessions).
Versions (TYPE=50 or 22, as v4_count.py: band-pass 30-115 kHz / 15-35 kHz, set-2 calls sampled 3x, same network and steps):
  base     as SqueakID
  filt     impact filter on every spectrogram, training and use: each frame minus its median over the neighbouring 41 rows
           (20 kHz). Impacts of movement cover the whole band in one frame and are removed; calls are narrow and stay.
  mix      training only: half of the training windows of quiet recordings (set 1, no bedding) get movement noise added
           (background stretches with >= 20 impacts from training-fold recordings, -6 to +3 dB, power sum).
  filtmix  both
  gfilt    gentle impact filter: only on frames with an impact (>= 15 % of the 15-90 kHz rows > 10 dB) and their neighbours
  gfiltmix gentle filter + mix
Thresholds (activity, onset, confidence) are chosen on the other two folds and applied to the third (nested).
Output: output/v14_counter/{TYPE}_summary.csv (per group of recordings), {TYPE}_per_recording.csv; ~/perch_work/v14/oof_{TYPE}_{version}.pkl
Usage: TYPE=50 python v14_counter.py base filt mix filtmix"""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v14_common import *
import torch.nn as nn, torch.nn.functional as Fn
from scipy.ndimage import median_filter, maximum_filter1d
TYPE = os.environ.get("TYPE", "50"); VERS = sys.argv[1:] or ["base", "filt", "mix", "filtmix"]
OUT = os.path.join(P, "output/v14_counter"); W14 = os.path.expanduser("~/perch_work/v14"); os.makedirs(OUT, exist_ok=True)
dev = "cuda"; CROP, BS = 2048, 16; STEPS = 10000 if TYPE == "50" else 6000; GAP_FR = int(round(0.005 / HOP_S))
if os.environ.get("SMOKE"): STEPS = 30; OUT = W14 = "/tmp/claude-1000/s/529454075284/scratchpad/v14smoke"; os.makedirs(OUT, exist_ok=True)
BAND = (30.0, 115.0) if TYPE == "50" else (15.0, 35.0); rf = freqs[FSEL][::-1] / 1000; OUT_ROWS = torch.tensor((rf < BAND[0]) | (rf > BAND[1]), device=dev)

# ---------------- data
rec = pd.read_csv(f"{CUR}/recordings.csv"); rec = rec[(rec.split != "test") & (rec.n_calls + rec.n_calls_22khz > 0)]
if TYPE == "22": rec = rec[rec.source != "c3188"]                       # set 1 was not annotated for 22-kHz calls
cal = pd.read_csv(f"{CUR}/calls.csv" if TYPE == "50" else f"{CUR}/calls_22khz.csv"); cal = cal[cal["sound.files"].isin(rec["sound.files"])]
rec = rec.assign(group=rec.source.map(GROUP), unit=np.where(rec.source == "c3188", rec.session, rec["sound.files"])).reset_index(drop=True)
fold = {}
for src, g in rec.groupby("source"):                                    # balanced: units sorted by calls, dealt in turn
    u = g.groupby("unit")["n_calls" if TYPE == "50" else "n_calls_22khz"].sum().sort_values(ascending=False).index
    for i, x in enumerate(u): fold[x] = i % 3
rec["fold"] = rec.unit.map(fold)
FILES = rec["sound.files"].tolist(); SRC = dict(zip(FILES, rec.source)); FOLD = dict(zip(FILES, rec.fold))
t0 = time.time(); spec, targ = {}, {}
for f in FILES:
    s = spectrogram(os.path.join(DIRS[SRC[f]], f)); spec[f] = s; T = s.shape[1]; y = np.zeros((3, T), np.uint8); g = cal[cal["sound.files"] == f]
    for a, b in zip(g.start, g.end):
        f0 = int(np.clip(np.round(time_to_frame(a)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(b)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1, max(f0 - 1, 0):f0 + 2] = 1; y[2, max(f1 - 2, 0):f1 + 1] = 1
    targ[f] = y
print(f"TYPE {TYPE}: {len(FILES)} recordings, {len(cal)} calls, spectrograms {(time.time() - t0) / 60:.1f} min", flush=True)
print(rec.groupby(["group", "fold"]).agg(recordings=("unit", "size"), calls=("n_calls" if TYPE == "50" else "n_calls_22khz", "sum")).to_string(), flush=True)
bank = pd.read_csv(f"{W14}/noise_bank.csv"); bank = bank[(bank.impacts >= 20) & bank.file.isin(FILES)]
bank["a"] = (bank.start / HOP_S).round().astype(int)

# ---------------- input transforms (on the GPU, batch x rows x frames, values 0-1 = 0-40 dB over the row median)
def impact_filter(x, k=41):
    p = k // 2; z = Fn.pad(x.unsqueeze(1), (0, 0, p, p), mode="reflect").squeeze(1); out = torch.empty_like(x)
    for a in range(0, x.shape[2], 8192): out[:, :, a:a + 8192] = (x[:, :, a:a + 8192] - z[:, :, a:a + 8192].unfold(1, k, 1).median(-1).values).clamp(0, 1)
    return out
LOW90 = torch.tensor(rf <= 90, device=dev)
def gentle_filter(x):
    """impact filter only on frames with an impact (>= 15 % of the 15-90 kHz rows > 10 dB) and the frame on each side"""
    imp = ((x[:, LOW90] > 0.25).float().mean(1, keepdim=True) >= 0.15).float()
    imp = Fn.max_pool1d(imp, 3, 1, 1) > 0; return torch.where(imp, impact_filter(x), x)
def prep(x, filt):
    if filt == "gentle": x = gentle_filter(x)
    elif filt: x = impact_filter(x)
    return x.masked_fill(OUT_ROWS.view(1, -1, 1), 0)
def add_noise(x, nz, g):
    pw = 10 ** (x * 4) + 10 ** ((nz * 40 + g) / 10) - 1; return (10 * torch.log10(pw.clamp_min(1)) / 40).clamp(0, 1)

class LightNet(nn.Module):                                              # = v3_light.py / SqueakID
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.b1, self.b2, self.b3, self.b4 = blk(1, 8), blk(8, 16), blk(16, 32), blk(32, 64); nf = NF // 2 // 2 // 2 // 2
        self.proj = nn.Linear(64 * nf, 128); self.gru = nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.fine = nn.Sequential(nn.Conv1d(128 + 16, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 3, 5, padding=2))
    def forward(self, x):
        T = x.shape[2]; h1 = self.b1(x.unsqueeze(1)); sk = torch.cat([h1.mean(2), h1.amax(2)], 1)
        h = self.b2(Fn.max_pool2d(h1, (2, 2))); h = self.b3(Fn.max_pool2d(h, (2, 2))); h = self.b4(Fn.max_pool2d(h, (2, 1))); h = Fn.max_pool2d(h, (2, 1))
        B, C, Fp, Tq = h.shape; h = torch.relu(self.proj(h.permute(0, 3, 1, 2).reshape(B, Tq, C * Fp))); h, _ = self.gru(h)
        h = Fn.interpolate(h.permute(0, 2, 1), size=T, mode="linear", align_corners=False); return self.fine(torch.cat([h, sk], 1))

def train(trf, filt, mix, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); tr = set(trf)
    c = cal[cal["sound.files"].isin(tr)]; c = pd.concat([c] + [c[c["sound.files"].map(SRC) == "bedding"]] * 2)    # set-2 calls 3x
    ev = list(zip(c["sound.files"], np.round(time_to_frame(c.start.values)).astype(int))); ln = np.array([spec[f].shape[1] for f in trf], float)
    nb = bank[bank.file.isin(tr)]; nb = list(zip(nb.file, nb.a))
    net = LightNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS); PW = torch.tensor([1, 5, 5], device=dev).view(1, 3, 1).float()
    for step in range(STEPS):
        X = np.zeros((BS, NF, CROP), np.uint8); Y = np.zeros((BS, 3, CROP), np.uint8); N = np.zeros((BS, NF, CROP), np.uint8); use = np.zeros(BS, bool)
        for b in range(BS):
            if rng.random() < 0.7: f, c0 = ev[rng.integers(len(ev))]; s0 = c0 - rng.integers(100, CROP - 100)
            else: f = trf[rng.choice(len(ln), p=ln / ln.sum())]; s0 = rng.integers(0, spec[f].shape[1] - CROP)
            s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Y[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
            if mix and SRC[f] != "bedding" and rng.random() < 0.5:
                use[b] = True
                for k in range(0, CROP, TILE_W): g_, a_ = nb[rng.integers(len(nb))]; w = min(TILE_W, CROP - k); N[b, :, k:k + w] = spec[g_][:, a_:a_ + w]
        x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Y).to(dev).float()
        if use.any():
            u = torch.from_numpy(use).to(dev); g = torch.empty(BS, 1, 1, device=dev).uniform_(-6, 3)
            x = torch.where(u.view(-1, 1, 1), add_noise(x, torch.from_numpy(N).to(dev).float() / 255, g), x)
        x = torch.roll(x, int(rng.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
        x = prep(x.clamp(0, 1), filt); net.train()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=PW)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
    return net.eval()

@torch.no_grad()
def probs(net, f, filt, chunk=32768, margin=1024):
    s = spec[f]; T = s.shape[1]; out = np.zeros((3, T), np.float16)
    for a in range(0, T, chunk):
        lo, hi = max(a - margin, 0), min(a + chunk + margin, T)
        p = torch.sigmoid(net(prep(torch.from_numpy(s[:, lo:hi]).to(dev).float().unsqueeze(0) / 255, filt)))[0].cpu().numpy()
        out[:, a:min(a + chunk, T)] = p[:, a - lo:a - lo + min(chunk, T - a)]
    return out

# ---------------- decoding and scoring (as v3_light.py; one-to-one matching, overlap / union >= 0.5)
def decode(p, ta, to):
    act = median_filter(p[0].astype(np.float32), 3) > ta; d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 3; segs = []
    for a, b in zip(st[keep], en[keep]):
        if segs and a - segs[-1][1] < GAP_FR: segs[-1][1] = b
        else: segs.append([a, b])
    on = p[1].astype(np.float32); pk = np.where((on > to) & (on == maximum_filter1d(on, 9)))[0]; out = []
    for a, b in segs:
        e = [a] + [k for k in pk if a + 8 <= k <= b - 8] + [b]
        for i in range(len(e) - 1): out.append((e[i], e[i + 1], float(p[0, e[i]:e[i + 1]].astype(np.float32).mean())))
    o = np.array(out, float).reshape(-1, 3); return pd.DataFrame({"start": (o[:, 0] * HOP + NFFT / 2) / SR - HOP_S / 2, "end": ((o[:, 1] - 1) * HOP + NFFT / 2) / SR + HOP_S / 2, "p_mean": o[:, 2]})
def n_match(d, g):
    if not len(d) or not len(g): return 0
    it = np.clip(np.minimum(d.end.values[:, None], g.end.values) - np.maximum(d.start.values[:, None], g.start.values), 0, None)
    iou = it / (np.maximum(d.end.values[:, None], g.end.values) - np.minimum(d.start.values[:, None], g.start.values)); a, b, n = set(), set(), 0
    for j in np.argsort(-iou, axis=None):
        i1, i2 = np.unravel_index(j, iou.shape)
        if iou[i1, i2] < 0.5: break
        if i1 in a or i2 in b: continue
        a.add(i1); b.add(i2); n += 1
    return n
GT = {f: g[["start", "end"]].reset_index(drop=True) for f, g in cal.groupby("sound.files")}
def per_rec(PR, fl, ta, to, cf):
    r = []
    for f in fl:
        d = decode(PR[f], ta, to); d = d[d.p_mean >= cf].reset_index(drop=True); g = GT.get(f, pd.DataFrame(columns=["start", "end"]))
        r.append({"file": f, "true": len(g), "pred": len(d), "tp": n_match(d, g)})
    return pd.DataFrame(r)
def f1(r): return 2 * r.tp.sum() / max(r.true.sum() + r.pred.sum(), 1)
GRID = [(a, o, c) for a in (0.3, 0.4, 0.5, 0.6, 0.7) for o in (0.5, 0.7, 0.9, 1.01) for c in (0.0, 0.5, 0.6, 0.7, 0.8)]

if __name__ == "__main__":
    for v in VERS:
        fo = f"{W14}/oof_{TYPE}_{v}.pkl"; filt, mix = ("gentle" if v.startswith("gfilt") else "filt" in v), "mix" in v
        if not os.path.exists(fo):
            PR = {}
            for k in range(3):
                t1 = time.time(); net = train([f for f in FILES if FOLD[f] != k], filt, mix, 100 + k)
                for f in FILES:
                    if FOLD[f] == k: PR[f] = probs(net, f, filt)
                del net; torch.cuda.empty_cache(); print(f"  {v} fold {k}: {(time.time() - t1) / 60:.1f} min", flush=True)
            pickle.dump(PR, open(fo, "wb"))
        PR = pickle.load(open(fo, "rb")); rows = []
        for k in range(3):                                              # nested: thresholds from the other two folds
            oth = [f for f in FILES if FOLD[f] != k]; best = max(GRID, key=lambda t: f1(per_rec(PR, oth, *t)))
            rows.append(per_rec(PR, [f for f in FILES if FOLD[f] == k], *best).assign(fold=k, thresholds=str(best)))
        R = pd.concat(rows).assign(version=v, group=lambda d: d.file.map(dict(zip(FILES, rec.group))))
        pr = f"{OUT}/{TYPE}_per_recording.csv"; R0 = pd.read_csv(pr) if os.path.exists(pr) else pd.DataFrame(); R0 = R0[R0.version != v] if len(R0) else R0
        R = pd.concat([R0, R]); R.to_csv(pr, index=False)
        S = []
        for (ver, grp), d in pd.concat([R.assign(group="All"), R]).groupby(["version", "group"]):
            S.append({"version": ver, "group": grp, "recordings": len(d), "calls": int(d.true.sum()), "recall": d.tp.sum() / max(d.true.sum(), 1),
                      "precision": d.tp.sum() / max(d.pred.sum(), 1), "f1": f1(d), "count_error": int((d.pred - d.true).abs().sum()),
                      "count_error_pct": 100 * (d.pred - d.true).abs().sum() / max(d.true.sum(), 1)})
        S = pd.DataFrame(S); S.round(4).to_csv(f"{OUT}/{TYPE}_summary.csv", index=False)
        print(S[S.version == v].round(3).to_string(index=False), flush=True)
