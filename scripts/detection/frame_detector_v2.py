"""Frame-level USV detector + sub-unit classifier on whole recordings.

The model reads the native 250 kHz spectrogram of the whole recording (1.024-ms frames, 15-120 kHz)
and outputs, for every frame:
  activity  probability that a USV sub-unit is present
  class     probability that a flat / trill / complex sub-unit is present (multi-label: 18% of
            sub-units overlap the next one in time)
  onset     probability that a sub-unit starts at this frame (separates sub-units inside a call)
  offset    probability that a sub-unit ends at this frame
Decoding: frames above the activity threshold form segments; segments separated by < 5 ms are joined
into calls (same 5-ms rule as the manual data); onset peaks split each call into sub-units, each
labelled with its mean class probabilities; the call subtype comes from the sub-unit sequence with
the step-2 rule (majority subtype per sequence in the TRAINING calls).
Split: whole recording sessions (data/processed/detection_split.csv): train 80 recordings,
val 12 (threshold tuning, checkpoint), test 36 (18 without USVs).

v2: trained and evaluated only on the 78 annotated recordings (the 50 non-annotated recordings contain
unannotated USVs and were wrongly used as background in v1).

Usage: python frame_detector_v2.py <out_dir>
"""
import sys, os, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.ndimage import maximum_filter1d, median_filter
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, classification_report
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_common import *

out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1); np.random.seed(1); rng = np.random.default_rng(1)
dev = "cuda"
CLASSES = ["complex", "flat", "trill"]
GAP_FR = 0.005 / HOP_S  # 5-ms rule in frames

# ---------------- data
split = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv"))
split = split[split.n > 0].reset_index(drop=True)  # v2: only annotated recordings (the other 50 were never annotated but contain USVs)
su = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"),
                 usecols=["sound.files", "start", "end", "subtype.label", "call_id"])
calls_all = pd.read_csv(os.path.join(P, "data/processed/call_level_features.csv"), usecols=["call_id", "subtype"])
calls_all["subtype"] = calls_all.subtype.str.replace("[- ]", ".", regex=True)
su = su.merge(calls_all, on="call_id").sort_values(["sound.files", "start"]).reset_index(drop=True)

t0 = time.time()
spec, targ = {}, {}
for _, r in split.iterrows():
    s = file_spectrogram(os.path.join(AUDIO_DIR, r.flac)); spec[r.flac] = s
    T = s.shape[1]; y = np.zeros((6, T), np.uint8)  # activity, complex, flat, trill, onset, offset
    for _, a in su[su["sound.files"] == r.flac].iterrows():
        f0 = int(np.clip(np.round(time_to_frame(a.start)), 0, T - 1)); f1 = int(np.clip(np.round(time_to_frame(a.end)), f0 + 1, T))
        y[0, f0:f1] = 1; y[1 + CLASSES.index(a["subtype.label"]), f0:f1] = 1
        y[4, max(f0 - 1, 0):f0 + 2] = 1; y[5, max(f1 - 2, 0):f1 + 1] = 1
    targ[r.flac] = y
print(f"spectrograms ready ({(time.time() - t0) / 60:.1f} min)", flush=True)
files = {s: split.flac[split.set == s].tolist() for s in ["train", "val", "test"]}
tr_su = su[su["sound.files"].isin(files["train"])]

# ---------------- model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        ch, layers, c_in = [16, 32, 64, 128], [], 1
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d((2, 1))]
            c_in = c
        self.cnn = nn.Sequential(*layers)
        nf = NF
        for _ in ch: nf //= 2
        self.proj = nn.Linear(ch[-1] * nf, 256)
        self.gru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(256, 6)
    def forward(self, x):                     # x: B x F x T  (0-1)
        h = self.cnn(x.unsqueeze(1))          # B x C x F' x T
        B, C, Fp, T = h.shape
        h = self.proj(h.permute(0, 3, 1, 2).reshape(B, T, C * Fp))
        h, _ = self.gru(torch.relu(h))
        return self.head(h).permute(0, 2, 1)  # B x 6 x T (logits)

CROP, BS = 2048, 12
tr_events = [(f, int(time_to_frame(s))) for f, s in zip(tr_su["sound.files"], tr_su.start)]
tr_len = np.array([spec[f].shape[1] for f in files["train"]], float)

def sample_batch():
    X = np.zeros((BS, NF, CROP), np.uint8); Y = np.zeros((BS, 6, CROP), np.uint8)
    for b in range(BS):
        if rng.random() < 0.7:
            f, c = tr_events[rng.integers(len(tr_events))]; s0 = c - rng.integers(100, CROP - 100)
        else:
            f = files["train"][rng.choice(len(tr_len), p=tr_len / tr_len.sum())]; s0 = rng.integers(0, spec[f].shape[1] - CROP)
        s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP))
        X[b], Y[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
    x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Y).to(dev).float()
    x = torch.roll(x, int(rng.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
    return x.clamp(0, 1), y

POS_W = torch.tensor([1, 1, 1, 1, 5, 5], device=dev).view(1, 6, 1).float()

@torch.no_grad()
def predict_file(net, f, chunk=32768, margin=1024):
    net.eval(); s = spec[f]; T = s.shape[1]; out = np.zeros((6, T), np.float32)
    for a in range(0, T, chunk):
        lo, hi = max(a - margin, 0), min(a + chunk + margin, T)
        x = torch.from_numpy(s[:, lo:hi]).to(dev).float().unsqueeze(0) / 255
        with torch.autocast("cuda", enabled=False):
            p = torch.sigmoid(net(x).float())[0].cpu().numpy()
        out[:, a:min(a + chunk, T)] = p[:, a - lo:a - lo + min(chunk, T - a)]
    return out

# ---------------- decoding
def decode(p, thr_a, thr_o):
    act = median_filter(p[0], 3) > thr_a
    d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 3; st, en = st[keep], en[keep]
    calls = []
    for a, b in zip(st, en):
        if calls and a - calls[-1][1] < GAP_FR: calls[-1][1] = b
        else: calls.append([a, b])
    on = p[4]; peaks = (on > thr_o) & (on == maximum_filter1d(on, 7))
    res = []
    for a, b in calls:
        bnd = [k for k in np.where(peaks[max(a - 2, 0):b - 2])[0] + max(a - 2, 0)]
        bnd = sorted(set([a] + [k for k in bnd if k - a >= 4]))
        bnd = [k for i, k in enumerate(bnd) if i == 0 or k - bnd[i - 1] >= 4]
        edges = bnd + [b]; seq = []
        for i in range(len(bnd)):
            seg = slice(edges[i], max(edges[i + 1], edges[i] + 1))
            seq.append(CLASSES[int(p[1:4, seg].mean(1).argmax())])
        res.append((frame_to_time(a) - HOP_S / 2, frame_to_time(b - 1) + HOP_S / 2, "-".join(seq)))
    return pd.DataFrame(res, columns=["start", "end", "seq"])

def gt_calls(fl):
    g = su[su["sound.files"].isin(fl)].groupby("call_id")
    return pd.DataFrame({"sound.files": g["sound.files"].first(), "start": g.start.min(), "end": g.end.max(),
                         "seq": g["subtype.label"].agg("-".join), "subtype": g.subtype.first(), "n_sub": g.size()}).reset_index()

def match(pred, gt, min_iou=0.5):
    """greedy one-to-one matching by temporal IoU within a recording; returns list of (i_pred, i_gt, iou)"""
    pairs = []
    for f in set(gt["sound.files"]) | set(pred["sound.files"]):
        P_, G_ = pred[pred["sound.files"] == f], gt[gt["sound.files"] == f]
        if len(P_) == 0 or len(G_) == 0: continue
        ps, pe, gs, ge = P_.start.values[:, None], P_.end.values[:, None], G_.start.values[None], G_.end.values[None]
        inter = np.clip(np.minimum(pe, ge) - np.maximum(ps, gs), 0, None)
        iou = inter / (np.maximum(pe, ge) - np.minimum(ps, gs))
        cand = np.argwhere(iou >= min_iou); cand = cand[np.argsort(-iou[cand[:, 0], cand[:, 1]])]
        up, ug = set(), set()
        for i, j in cand:
            if i in up or j in ug: continue
            up.add(i); ug.add(j); pairs.append((P_.index[i], G_.index[j], iou[i, j]))
    return pairs

lookup = gt_calls(files["train"]).groupby("seq")["subtype"].agg(lambda s: s.value_counts().index[0]).to_dict()
def fallback(seq):
    u = seq.split("-")
    if len(u) == 1: return u[0]
    if "complex" in u: return "complex.trills" if u.count("trill") >= u.count("flat") else "complex.flat"
    if "flat" in u and "trill" in u: return "step.flat.trills"
    return "step.flat" if u[0] == "flat" else "step.trills.trills"
rule = lambda seq: lookup.get(seq, fallback(seq))

def evaluate(probs, fl, thr_a, thr_o):
    pred = pd.concat([decode(probs[f], thr_a, thr_o).assign(**{"sound.files": f}) for f in fl], ignore_index=True)
    gt = gt_calls(fl).reset_index(drop=True)
    m = match(pred, gt)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]
    tp = len(m); prec = tp / max(len(pred), 1); rec = tp / max(len(gt), 1)
    r = {"thr_activity": thr_a, "thr_onset": thr_o, "gt_calls": len(gt), "pred_calls": len(pred), "matched": tp,
         "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9)}
    if tp:
        mp, mg = pred.loc[ip].reset_index(drop=True), gt.loc[ig].reset_index(drop=True)
        r["onset_err_ms_median"] = np.median(np.abs(mp.start - mg.start)) * 1000
        r["offset_err_ms_median"] = np.median(np.abs(mp.end - mg.end)) * 1000
        r["onset_err_ms_mean"] = np.mean(np.abs(mp.start - mg.start)) * 1000
        r["offset_err_ms_mean"] = np.mean(np.abs(mp.end - mg.end)) * 1000
        r["n_subunits_correct"] = np.mean(mp.seq.str.count("-") == mg.seq.str.count("-"))
        r["sequence_correct"] = np.mean(mp.seq.values == mg.seq.values)
        ps = mp.seq.map(rule)
        r["subtype_acc_matched"] = accuracy_score(mg.subtype, ps)
        r["subtype_balacc_matched"] = balanced_accuracy_score(mg.subtype, ps)
        r["subtype_kappa_matched"] = cohen_kappa_score(mg.subtype, ps)
        r["detected_and_correct_subtype"] = np.sum(mg.subtype.values == ps.values) / len(gt)
    cnt = pd.DataFrame({"gt": gt.groupby("sound.files").size(), "pred": pred.groupby("sound.files").size()}).reindex(fl).fillna(0)
    r["count_corr"] = np.corrcoef(cnt["gt"], cnt["pred"])[0, 1]
    r["false_calls_in_recordings_without_usv"] = int(cnt["pred"][cnt["gt"] == 0].sum())
    r["recordings_without_usv"] = int((cnt["gt"] == 0).sum())
    return r, pred, gt, m, cnt

def subunit_accuracy(probs, fl):
    """sub-unit classification given the manual boundaries: argmax of mean class prob over each sub-unit"""
    a = su[su["sound.files"].isin(fl)]; pr = []
    for f, s, e in zip(a["sound.files"], a.start, a.end):
        f0 = int(np.round(time_to_frame(s))); f1 = max(int(np.round(time_to_frame(e))), f0 + 1)
        pr.append(CLASSES[int(probs[f][1:4, f0:f1].mean(1).argmax())])
    return accuracy_score(a["subtype.label"], pr), cohen_kappa_score(a["subtype.label"], pr)

def grid(probs, fl):
    rows = [evaluate(probs, fl, a, o)[0] for a in [0.3, 0.4, 0.5, 0.6, 0.7] for o in [0.2, 0.3, 0.4, 0.5, 0.6]]
    return pd.DataFrame(rows)

# ---------------- training
net = Net().to(dev)
STEPS = 8000
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS)
best, t0 = -1, time.time()
for step in range(1, STEPS + 1):
    net.train(); x, y = sample_batch()
    with torch.autocast("cuda", enabled=False):
        logit = net(x)
    loss = Fn.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=POS_W)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sched.step()
    if step % 1000 == 0:
        vp = {f: predict_file(net, f) for f in files["val"]}
        g = grid(vp, files["val"]); score = g.f1.max() + g.subtype_acc_matched.max()
        print(f"step {step} loss {loss.item():.4f}  val call F1 {g.f1.max():.3f}  subtype acc {g.subtype_acc_matched.max():.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if score > best: best = score; torch.save(net.state_dict(), os.path.join(os.path.expanduser("~/perch_work/det"), "frame_detector_v2.pt"))

# ---------------- thresholds on val, evaluation on test
net.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/frame_detector_v2.pt")))
vp = {f: predict_file(net, f) for f in files["val"]}
g = grid(vp, files["val"]); g.round(3).to_csv(os.path.join(out_dir, "val_threshold_grid.csv"), index=False)
thr_a = g.sort_values("f1").thr_activity.iloc[-1]
thr_o = g[g.thr_activity == thr_a].sort_values("subtype_acc_matched").thr_onset.iloc[-1]
print("thresholds (val):", thr_a, thr_o)

tp_ = {f: predict_file(net, f) for f in files["test"]}
res, pred, gt, m, cnt = evaluate(tp_, files["test"], thr_a, thr_o)
res["subunit_acc_manual_boundaries"], res["subunit_kappa_manual_boundaries"] = subunit_accuracy(tp_, files["test"])
m02 = match(pred, gt, 0.2); res["recall_iou0.2"] = len(m02) / len(gt); res["precision_iou0.2"] = len(m02) / max(len(pred), 1)
pd.Series(res).round(4).to_csv(os.path.join(out_dir, "test_summary.csv"), header=["value"])
print(pd.Series(res).round(3).to_string())

mp, mg = pred.loc[[a for a, _, _ in m]].reset_index(drop=True), gt.loc[[b for _, b, _ in m]].reset_index(drop=True)
labels = sorted(gt.subtype.unique())
rep = pd.DataFrame(classification_report(mg.subtype, mp.seq.map(rule), labels=labels, output_dict=True, zero_division=0)).T.loc[labels]
rep["recall_all_gt_calls"] = [np.sum((mg.subtype == l) & (mp.seq.map(rule) == l)) / np.sum(gt.subtype == l) for l in labels]
rep.round(3).to_csv(os.path.join(out_dir, "test_per_subtype.csv")); print(rep.round(2).to_string())
pred.assign(subtype=pred.seq.map(rule)).to_csv(os.path.join(out_dir, "test_predicted_calls.csv"), index=False)
cnt.to_csv(os.path.join(out_dir, "test_counts_per_recording.csv"))
