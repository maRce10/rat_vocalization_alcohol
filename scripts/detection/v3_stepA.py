"""Step A: cache detected calls / sub-units with probabilities for val + test (existing v2 models, with TTA),
then evaluate cheap improvements: probabilistic sequence rule, TTA, prior correction, quantification adjustment."""
import os, sys, time, itertools, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_lib import *
load(globals(), ("val", "test"))
import torch, torchvision, soundfile as sf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from v3_congruence import congruence
dev = "cuda"
LAB = sorted(su.subtype.unique())
det = Net().to(dev); det.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/frame_detector_v2.pt")))
gr = pd.read_csv(os.path.join(P, "output/frame_detector_v2/val_threshold_grid.csv"))
thr_a = gr.sort_values("f1").thr_activity.iloc[-1]; thr_o = gr[gr.thr_activity == thr_a].sort_values("subtype_acc_matched").thr_onset.iloc[-1]
sub_net = resnet(3); sub_net.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/subunit_cnn_timemask_v2.pt")))
call_net = resnet(len(LAB)); call_net.load_state_dict(torch.load(os.path.expanduser("~/perch_work/det/call_cnn_v2.pt")))

@torch.no_grad()
def predict_tta(net, X, T, shifts=((0, 0), (0, 3), (0, -3), (2, 0), (-2, 0))):
    net.eval(); Xg = torch.from_numpy(X).to(dev); out = []
    for i in range(0, len(X), 512):
        idx = np.arange(i, min(i + 512, len(X))); xb = make_batch(Xg, T, idx, False, 0); acc = 0
        for df_, dt in shifts:
            acc = acc + torch.softmax(net(torch.roll(xb, (df_, dt), (2, 3))), 1)
        out.append((acc / len(shifts)).cpu().numpy())
    return np.concatenate(out)

def run(fl):
    U, C = [], []
    for f in fl:
        p = predict_file(det, f); u = decode_units(p)
        if len(u) == 0: continue
        u["sound.files"] = f; U.append(u)
    u = pd.concat(U, ignore_index=True)
    Iu, Tu = file_windows(u, **SUB_KW)
    pc0 = cnn_predict(sub_net, Iu, Tu); pct = predict_tta(sub_net, Iu, Tu)
    pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pdt = pdt / pdt.sum(1, keepdims=True)
    for j, c in enumerate(CLASSES): u[f"cnn_p_{c}"] = pc0[:, j]; u[f"cnntta_p_{c}"] = pct[:, j]; u[f"detn_p_{c}"] = pdt[:, j]
    c = u.groupby(["sound.files", "call"]).agg(start=("call_start", "first"), end=("call_end", "first"), n_sub=("start", "size")).reset_index()
    Ik, Tk = file_windows(c, **CALL_KW)
    pk0 = cnn_predict(call_net, Ik, Tk); pkt = predict_tta(call_net, Ik, Tk)
    for j, l in enumerate(LAB): c[f"call_p_{l}"] = pk0[:, j]; c[f"calltta_p_{l}"] = pkt[:, j]
    return u, c

t0 = time.time()
cache = os.path.join(V3, "stepA_cache.pkl")
if os.path.exists(cache): D = pickle.load(open(cache, "rb"))
else:
    D = {s: run(files[s]) for s in ["val", "test"]}; pickle.dump(D, open(cache, "wb"))
print(f"cache ready ({(time.time() - t0) / 60:.1f} min)", flush=True)

# P(subtype | sequence) from training calls (Laplace-smoothed; unseen sequences -> fallback rule)
trc = gt_calls(files["train"])
tab = pd.crosstab(trc.seq, trc.subtype).reindex(columns=LAB, fill_value=0)
def p_sub_given_seq(seq):
    if seq in tab.index:
        v = tab.loc[seq].values + 0.1; return v / v.sum()
    v = np.full(len(LAB), 0.02); v[LAB.index(fallback(seq))] = 1; return v / v.sum()
_cache = {}
def prob_rule(P_units, maxn=7):
    """P_units: n x 3 sub-unit class probs -> subtype probability marginalising over sequences."""
    n = len(P_units)
    if n > maxn:  # too many combos: argmax sequence
        return p_sub_given_seq("-".join(np.array(CLASSES)[P_units.argmax(1)]))
    out = np.zeros(len(LAB))
    for combo in itertools.product(range(3), repeat=n):
        w = np.prod(P_units[np.arange(n), combo])
        if w < 1e-4: continue
        s = "-".join(CLASSES[k] for k in combo)
        if s not in _cache: _cache[s] = p_sub_given_seq(s)
        out += w * _cache[s]
    return out / out.sum()

def build(s, unit_src, call_src):
    u, c = D[s]; c = c.copy()
    if unit_src == "avg": Pu = (u[[f"detn_p_{k}" for k in CLASSES]].values + u[[f"cnn_p_{k}" for k in CLASSES]].values) / 2
    elif unit_src == "avgtta": Pu = (u[[f"detn_p_{k}" for k in CLASSES]].values + u[[f"cnntta_p_{k}" for k in CLASSES]].values) / 2
    u = u.assign(**{f"pu_{k}": Pu[:, j] for j, k in enumerate(CLASSES)}); u["lab"] = np.array(CLASSES)[Pu.argmax(1)]
    g = u.groupby(["sound.files", "call"], sort=False)
    seq = g["lab"].agg("-".join); c["seq"] = c.set_index(["sound.files", "call"]).index.map(seq)
    c["rule"] = c.seq.map(rule)
    pr = {k: prob_rule(v[[f"pu_{j}" for j in CLASSES]].values) for k, v in g}
    c[[f"prule_{l}" for l in LAB]] = np.stack([pr[k] for k in zip(c["sound.files"], c.call)])
    c[[f"pcall_{l}" for l in LAB]] = c[[f"{call_src}_p_{l}" for l in LAB]].values
    return c

def predict(c, method, w, tau=0.0, prior=None):
    PK = c[[f"pcall_{l}" for l in LAB]].values
    if method == "onehot": R = np.stack([(c.rule == l).values for l in LAB], 1).astype(float)
    else: R = c[[f"prule_{l}" for l in LAB]].values
    p = w * PK + (1 - w) * R
    if tau and prior is not None: p = p / prior ** tau
    return np.array(LAB)[p.argmax(1)]

def evalset(c, s, pred):
    gt = gt_calls(files[s]).reset_index(drop=True); c = c.reset_index(drop=True); m = match(c, gt)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]; ps, ys = pred[ip], gt.subtype.values[ig]
    return {"acc": accuracy_score(ys, ps), "balacc": balanced_accuracy_score(ys, ps), "kappa": cohen_kappa_score(ys, ps),
            "det_and_correct": np.sum(ys == ps) / len(gt)}, gt, (ip, ig)

prior = trc.subtype.value_counts(normalize=True).reindex(LAB).values
results, best = [], None
configs = [(m, us, cs) for m in ["onehot", "prob"] for us in ["avg", "avgtta"] for cs in ["call", "calltta"]]
for m, us, cs in configs:
    cv, ct = build("val", us, cs), build("test", us, cs)
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        for tau in [0, 0.25, 0.5]:
            rv, _, _ = evalset(cv, "val", predict(cv, m, w, tau, prior)); rt, _, _ = evalset(ct, "test", predict(ct, m, w, tau, prior))
            results.append({"rule": m, "units": us, "call": cs, "w": w, "tau": tau, **{f"val_{k}": v for k, v in rv.items()}, **{f"test_{k}": v for k, v in rt.items()}})
R = pd.DataFrame(results); R["val_score"] = R.val_acc + R.val_balacc
R.round(4).to_csv(os.path.join(V3, "stepA_grid.csv"), index=False)
sel = R.loc[R.groupby(["rule", "units", "call"]).val_score.idxmax()]
print(sel[["rule", "units", "call", "w", "tau", "val_acc", "val_balacc", "test_acc", "test_balacc", "test_kappa", "test_det_and_correct"]].round(3).to_string(index=False))
base = R[(R.rule == "onehot") & (R.units == "avg") & (R.call == "call") & (R.w == 0.7) & (R.tau == 0)]
print("baseline (v2 fusion):"); print(base[["test_acc", "test_balacc", "test_det_and_correct"]].round(3).to_string(index=False))
pickle.dump({"sel": sel, "tab": tab, "prior": prior}, open(os.path.join(V3, "stepA_sel.pkl"), "wb"))
