"""v6, realistic test: the best versions of v6_representations.py on calls DETECTED by the program (not with manual limits).
Uses the cached out-of-fold detections of v3_oof.py: 3 folds by session; each recording is detected by a detector and a piece
classifier that never saw its session. The call classifiers are trained on manual calls of the other sessions (+ val) and applied
to those detections, alone and combined with the sequence rule (0.7 / 0.3, as in SqueakID). The test recordings are not read.
Usage: python v6_detected.py version ...  -> output/v6_representations/detected_{version}_s{seed}.npy, detected_calls.csv"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v6_representations as v
from v6_representations import *

D, hold = [], []
for k in range(3):
    r = pickle.load(open(os.path.expanduser(f"~/perch_work/v3/oof_fold{k}.pkl"), "rb")); u, c = r["heldout"]; hold.append(r["heldout_files"])
    u = u.copy(); P3 = np.stack([(u[f"cnn_p_{x}"] + u[f"detn_p_{x}"]).values for x in ("complex", "flat", "trill")], 1)
    u["lab"] = np.array(["complex", "flat", "trill"])[P3.argmax(1)]
    c = c.merge(u.groupby(["sound.files", "call"])["lab"].agg("-".join).rename("seq").reset_index(), on=["sound.files", "call"])
    D.append(c[["sound.files", "start", "end", "seq"]].rename(columns={"sound.files": "file"}).assign(fold=k))
D = pd.concat(D, ignore_index=True)
for a in range(3):                                                        # the folds do not share sessions
    assert not set(C.session[C.file.isin(hold[a])]) & set(C.session[~C.file.isin(hold[a])]), "sessions shared between folds"

# manual pieces of each call -> sequence rule learned only from the training part of each fold
q = pd.read_csv(os.path.join(P, "data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv"), usecols=["start", "subtype.label", "call_id"])
C["seq"] = C.call_id.map(q.sort_values("start").groupby("call_id")["subtype.label"].agg("-".join))
def fallback(s):
    u = s.split("-")
    if len(u) == 1: return u[0]
    if "complex" in u: return "complex.trills" if u.count("trill") >= u.count("flat") else "complex.flat"
    if "flat" in u and "trill" in u: return "step.flat.trills"
    return "step.flat" if u[0] == "flat" else "step.trills.trills"
R = np.zeros((len(D), len(LAB)), np.float32)
for k in range(3):
    t = C[~C.file.isin(hold[k])]; lk = t.groupby("seq")["subtype"].agg(lambda s: s.value_counts().index[0]).to_dict()
    for i in D.index[D.fold == k]: R[i, LAB.index(lk.get(D.seq[i], fallback(D.seq[i])))] = 1

# match with the manual calls: one to one, overlap (intersection / union) of at least 0.5
G = C[C.file.isin(sum(hold, []))]; D["gt"] = -1
for f in G.file.unique():
    d, g_ = D[D.file == f], G[G.file == f]
    if not len(d): continue
    it = np.clip(np.minimum(d.end.values[:, None], g_.end.values) - np.maximum(d.start.values[:, None], g_.start.values), 0, None)
    iou = it / (np.maximum(d.end.values[:, None], g_.end.values) - np.minimum(d.start.values[:, None], g_.start.values)); a, b = set(), set()
    for j in np.argsort(-iou, axis=None):
        i1, i2 = np.unravel_index(j, iou.shape)
        if iou[i1, i2] < 0.5: break
        if i1 in a or i2 in b: continue
        a.add(i1); b.add(i2); D.loc[d.index[i1], "gt"] = g_.index[i2]
D.to_csv(f"{OUT}/detected_calls.csv", index=False); np.save(f"{OUT}/detected_rule.npy", R)
M = np.where(D["gt"] >= 0)[0]; yt = Y[D["gt"].values[M]]
print(f"{len(D)} detected calls, {len(G)} manual, {len(M)} matched: recall {len(M) / len(G):.3f}, precision {len(M) / len(D):.3f}; rule alone {np.mean(R[M].argmax(1) == yt):.4f}", flush=True)

def score(O, w):
    p = (w * O + (1 - w) * R)[M].argmax(1); return f"{accuracy_score(yt, p):.4f} / {balanced_accuracy_score(yt, p):.4f} / {cohen_kappa_score(yt, p):.4f}"
for name in sys.argv[1:]:
    todo = [s for s in (0, 1) if not os.path.exists(f"{OUT}/detected_{name}_s{s}.npy")]
    if todo: X, T, B, N = prepare(name); XD, TD = images(**{**IM.get(name, {}), "C": D}); XD = XD.to(dev)
    for seed in (0, 1):
        fo = f"{OUT}/detected_{name}_s{seed}.npy"
        if seed in todo:
            O = np.zeros((len(D), len(LAB)), np.float32)
            for k in range(3):
                h = C.file.isin(hold[k]).values; te = np.where(D.fold == k)[0]
                net = fit(name, X, T, B, N, np.where(~h)[0], C.session.values[h], 1000 + 100 * seed + k); O[te] = predict(net, XD, TD, te, name)
            np.save(fo, O)
        O = np.load(fo); print(f"{name} s{seed}: accuracy / balanced / kappa  classifier {score(O, 1.0)}   with rule {score(O, 0.7)}", flush=True)
    if todo: del X, XD; torch.cuda.empty_cache()
