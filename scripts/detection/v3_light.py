"""Light detector of whole USV calls (no sub-units, no classification), for fast counting on CPU.

Input: same 250 kHz spectrogram as the frame detector (1.024-ms frames, 15-120 kHz, 215 rows).
Model: small CNN that pools time x4 (8-16-32-64 channels) + 1-layer bidirectional GRU (64) at 4.1-ms
resolution, upsampled to 1.024 ms and refined with full-resolution features of the first block.
Outputs per frame: call activity, call onset, call offset (calls = manual sub-units joined when < 5 ms apart).
Decoding: activity > threshold, segments < 5 ms apart joined, onset peaks split long segments.
Trained on the train sessions, threshold / checkpoint on val, evaluated on the test sessions (as the other detectors).
Output: ~/perch_work/v3/light_det.pt, output/v3_light/
"""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v3_lib import *
load(globals(), ("train", "val", "test"))
import torch, torch.nn as nn, torch.nn.functional as Fn
dev = "cuda"; torch.manual_seed(5); rng = np.random.default_rng(5)
OUTD = os.path.join(P, "output/v3_light"); os.makedirs(OUTD, exist_ok=True)
STEPS, CROP, BS = 10000, 2048, 16
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE: STEPS = 1000; files["val"] = files["val"][:2]; files["test"] = files["test"][:3]; OUTD = os.path.join(V3, "smoke_light"); os.makedirs(OUTD, exist_ok=True)

# call-level targets: activity, onset, offset
calls_all_f = gt_calls(split.flac.tolist()).reset_index(drop=True)
ctarg = {}
for f in split.flac:
    T = spec[f].shape[1]; y = np.zeros((3, T), np.uint8)
    for s, e in zip(calls_all_f.start[calls_all_f["sound.files"] == f], calls_all_f.end[calls_all_f["sound.files"] == f]):
        f0 = int(np.clip(np.round(time_to_frame(s)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(e)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1, max(f0 - 1, 0):f0 + 2] = 1; y[2, max(f1 - 2, 0):f1 + 1] = 1
    ctarg[f] = y

class LightNet(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.b1, self.b2, self.b3, self.b4 = blk(1, 8), blk(8, 16), blk(16, 32), blk(32, 64)
        nf = NF // 2 // 2 // 2 // 2
        self.proj = nn.Linear(64 * nf, 128)
        self.gru = nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.fine = nn.Sequential(nn.Conv1d(128 + 16, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 3, 5, padding=2))
    def forward(self, x):                                   # x: B x F x T
        T = x.shape[2]; h1 = self.b1(x.unsqueeze(1))        # B x 8 x F x T
        sk = torch.cat([h1.mean(2), h1.amax(2)], 1)         # B x 16 x T (full-resolution skip)
        h = self.b2(Fn.max_pool2d(h1, (2, 2)))
        h = self.b3(Fn.max_pool2d(h, (2, 2)))
        h = self.b4(Fn.max_pool2d(h, (2, 1)))
        h = Fn.max_pool2d(h, (2, 1))                        # B x 64 x F/16 x T/4
        B, C, Fp, Tq = h.shape
        h = torch.relu(self.proj(h.permute(0, 3, 1, 2).reshape(B, Tq, C * Fp))); h, _ = self.gru(h)
        h = Fn.interpolate(h.permute(0, 2, 1), size=T, mode="linear", align_corners=False)
        return self.fine(torch.cat([h, sk], 1))             # B x 3 x T logits

trf = files["train"]; ev = [(f, int(time_to_frame(s))) for f, s in zip(calls_all_f["sound.files"], calls_all_f.start) if f in set(trf)]
ln = np.array([spec[f].shape[1] for f in trf], float)
def batch():
    X = np.zeros((BS, NF, CROP), np.uint8); Y = np.zeros((BS, 3, CROP), np.uint8)
    for b in range(BS):
        if rng.random() < 0.7: f, c = ev[rng.integers(len(ev))]; s0 = c - rng.integers(100, CROP - 100)
        else: f = trf[rng.choice(len(ln), p=ln / ln.sum())]; s0 = rng.integers(0, spec[f].shape[1] - CROP)
        s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Y[b] = spec[f][:, s0:s0 + CROP], ctarg[f][:, s0:s0 + CROP]
    x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Y).to(dev).float()
    x = torch.roll(x, int(rng.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
    return x.clamp(0, 1), y

@torch.no_grad()
def probs(net, f, d=dev, chunk=32768, margin=1024):
    net.eval(); s = spec[f]; T = s.shape[1]; out = np.zeros((3, T), np.float32)
    for a in range(0, T, chunk):
        lo, hi = max(a - margin, 0), min(a + chunk + margin, T)
        p = torch.sigmoid(net(torch.from_numpy(s[:, lo:hi]).to(d).float().unsqueeze(0) / 255))[0].cpu().numpy()
        out[:, a:min(a + chunk, T)] = p[:, a - lo:a - lo + min(chunk, T - a)]
    return out

def decode_calls(p, ta, to):
    act = median_filter(p[0], 3) > ta
    d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 3; st, en = st[keep], en[keep]; segs = []
    for a, b in zip(st, en):
        if segs and a - segs[-1][1] < GAP_FR: segs[-1][1] = b
        else: segs.append([a, b])
    on = p[1]; pk = np.where((on > to) & (on == maximum_filter1d(on, 9)))[0]; out = []
    for a, b in segs:                                       # split at strong onsets inside a segment (two calls touching)
        cut = [k for k in pk if a + 8 <= k <= b - 8]
        edges = [a] + cut + [b]
        for i in range(len(edges) - 1): out.append((frame_to_time(edges[i]) - HOP_S / 2, frame_to_time(edges[i + 1] - 1) + HOP_S / 2))
    return pd.DataFrame(out, columns=["start", "end"])

def ev_calls(P_, fl, ta, to):
    pred = pd.concat([decode_calls(P_[f], ta, to).assign(**{"sound.files": f}) for f in fl], ignore_index=True)
    gt = gt_calls(fl).reset_index(drop=True); m = match(pred, gt)
    tp = len(m); pr = tp / max(len(pred), 1); rc = tp / max(len(gt), 1)
    r = {"thr_activity": ta, "thr_onset": to, "gt_calls": len(gt), "pred_calls": len(pred), "recall": rc, "precision": pr, "f1": 2 * pr * rc / max(pr + rc, 1e-9)}
    if tp:
        ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
        r["onset_err_ms_median"] = np.median(np.abs(pred.start.values[ip] - gt.start.values[ig])) * 1000
        r["offset_err_ms_median"] = np.median(np.abs(pred.end.values[ip] - gt.end.values[ig])) * 1000
    cnt = pd.DataFrame({"gt": gt.groupby("sound.files").size(), "pred": pred.groupby("sound.files").size()}).reindex(fl).fillna(0)
    r["count_r"] = np.corrcoef(cnt["gt"], cnt["pred"])[0, 1]; r["count_ccc"] = ccc_(cnt["gt"].values, cnt["pred"].values)
    return r, cnt
def ccc_(x, y):
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)

net = LightNet().to(dev); print("parameters:", sum(p.numel() for p in net.parameters()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS)
PW = torch.tensor([1, 5, 5], device=dev).view(1, 3, 1).float(); best, state = -1, None; t0 = time.time()
for step in range(1, STEPS + 1):
    net.train(); x, y = batch()
    loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=PW)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
    if step % 1000 == 0 and step >= min(4000, STEPS):
        vp = {f: probs(net, f) for f in files["val"]}; r, _ = ev_calls(vp, files["val"], 0.5, 0.5)
        print(f"step {step} loss {loss.item():.4f} val F1 {r['f1']:.3f} R {r['recall']:.3f} P {r['precision']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if r["f1"] > best: best, state = r["f1"], {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(state); torch.save(state, os.path.join(V3, "smoke_light_det.pt" if SMOKE else "light_det.pt"))

# thresholds on val, evaluation on test
vp = {f: probs(net, f) for f in files["val"]}
G = pd.DataFrame([ev_calls(vp, files["val"], a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.5, 0.7, 0.9, 1.01]])
G.round(4).to_csv(os.path.join(OUTD, "val_threshold_grid.csv"), index=False)
b = G.sort_values("f1").iloc[-1]; ta, to = float(b.thr_activity), float(b.thr_onset); print("val thresholds:", ta, to, flush=True)
tp_ = {f: probs(net, f) for f in files["test"]}
r_light, cnt = ev_calls(tp_, files["test"], ta, to)
# reference: full frame detector (v2 and 4-model train+val ensemble) calls from the same evaluation code
ref = {}
for name, paths in [("frame detector v2 (1 model)", ["~/perch_work/det/frame_detector_v2.pt"]),
                    ("frame detector, 4 train+val models", [os.path.join(V3, f"full{k}_det.pt") for k in range(4)])]:
    nets = []
    for pth in paths:
        n = Net().to(dev); n.load_state_dict(torch.load(os.path.expanduser(pth))); nets.append(n)
    Pd = {f: np.mean([predict_file(n, f) for n in nets], 0) for f in files["test"]}
    pred = pd.concat([decode(Pd[f], 0.6, 0.6).assign(**{"sound.files": f}) for f in files["test"]], ignore_index=True)
    gt = gt_calls(files["test"]).reset_index(drop=True); m = match(pred, gt); ip, ig = [a for a, _, _ in m], [b_ for _, b_, _ in m]
    c2 = pd.DataFrame({"gt": gt.groupby("sound.files").size(), "pred": pred.groupby("sound.files").size()}).reindex(files["test"]).fillna(0)
    ref[name] = {"recall": len(m) / len(gt), "precision": len(m) / len(pred), "f1": 2 / (len(gt) / len(m) + len(pred) / len(m)),
                 "onset_err_ms_median": np.median(np.abs(pred.start.values[ip] - gt.start.values[ig])) * 1000,
                 "offset_err_ms_median": np.median(np.abs(pred.end.values[ip] - gt.end.values[ig])) * 1000,
                 "count_r": np.corrcoef(c2["gt"], c2["pred"])[0, 1], "count_ccc": ccc_(c2["gt"].values, c2["pred"].values)}
res = pd.DataFrame({"light call detector": {k: r_light[k] for k in ref[list(ref)[0]]}, **ref}).T
# CPU time on one 15-min test recording (4 threads)
torch.set_num_threads(4); f = max(files["test"], key=lambda f_: spec[f_].shape[1])
lc = LightNet(); lc.load_state_dict(state); lc.eval(); t = time.time(); probs(lc, f, "cpu"); t_light = time.time() - t
fc = Net(); fc.load_state_dict(torch.load(os.path.join(V3, "full0_det.pt"), map_location="cpu")); fc.eval()
def pf_cpu(net, s, chunk=32768, margin=1024):
    with torch.no_grad():
        for a in range(0, s.shape[1], chunk):
            lo, hi = max(a - margin, 0), min(a + chunk + margin, s.shape[1]); net(torch.from_numpy(s[:, lo:hi]).float().unsqueeze(0) / 255)
t = time.time(); pf_cpu(fc, spec[f]); t_full = time.time() - t
res["cpu_s_per_15min_4threads"] = [t_light, t_full, t_full * 4]
res.round(4).to_csv(os.path.join(OUTD, "test_comparison.csv"))
json.dump({"thr_activity": ta, "thr_onset": to}, open(os.path.join(V3, "light_det_thresholds.json"), "w"))
pd.set_option("display.width", 250); print(res.round(3).to_string())
print("per-recording counts (light):"); print(cnt.astype(int).to_string())
