"""v9: learning from recordings WITHOUT subtype labels (noisy student; Perch and BirdNET use self-distillation).
For each session fold: teachers trained on the manual calls of the other sessions label the calls found by the detector of that fold in
unannotated C3188 recordings (never of held-out or test sessions) and in the curated bedding / no-bedding recordings (which have no
subtypes); a student is trained on manual + unlabelled calls with strong augmentation. Scored on the detections of the held-out sessions.
Usage: python v9_student.py [res|eff ...]"""
import os, sys
ARCH = sys.argv[1:] or ["res"]; sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v7_overnight as w
from v7_overnight import *
from det_common import file_spectrogram_long
W9 = os.path.expanduser("~/perch_work/v9"); os.makedirs(W9, exist_ok=True); O9 = os.path.join(P, "output/v9_student"); os.makedirs(O9, exist_ok=True)

def unlabelled():
    """calls found by the detector of each fold: file (absolute path), start, end, fold"""
    fp = f"{W9}/unlabelled.csv"
    if os.path.exists(fp): return pd.read_csv(fp)
    g = {"__file__": os.path.join(HERE, "frame_detector_v2.py"), "__name__": "lib"}; exec("import sys, os\nsys.path.insert(0, %r)\nfrom v3_lib import *\nload(globals(), ())\n" % HERE, g)
    al = pd.read_csv(os.path.join(P, "data/processed/detection_split.csv")); test = set(al.session[al.set == "test"]); tr_s = al[(al.n == 0) & al.set.isin(["train", "val"]) & ~al.session.isin(test)]
    cur = os.path.expanduser("~/Dropbox/Projects/rat_usv_training_data"); rec = pd.read_csv(f"{cur}/data/processed/recordings.csv"); rec = rec[(rec.source != "c3188") & (rec.split == "train")]
    src = [(os.path.join(AUDIO_DIR, f), s) for f, s in zip(tr_s.flac, tr_s.session)] + [(f"{cur}/data/raw/audio/{a}/{b}", "external") for a, b in zip(rec.source, rec["sound.files"])]
    g["thr_a"] = g["thr_o"] = 0.6; nets = []
    for k in range(3): n = g["Net"]().to(dev); n.load_state_dict(torch.load(os.path.expanduser(f"~/perch_work/v3/fold{k}_det.pt"))); nets.append(n)
    hs = [set(C.session[C.file.isin(hold[k])]) for k in range(3)]; o = []
    for p_, s in src:
        info = sf.info(p_)
        if info.samplerate != SR: print("skip", p_, info.samplerate, flush=True); continue
        g["spec"]["u"] = file_spectrogram_long(p_)
        for k in range(3):
            if s in hs[k]: continue
            u = g["decode_units"](g["predict_file"](nets[k], "u"))
            if len(u): c = u.groupby("call").agg(start=("call_start", "first"), end=("call_end", "first")).reset_index(drop=True); o.append(c.assign(file=p_, fold=k, session=s))
    o = pd.concat(o, ignore_index=True); o = o[o.end - o.start >= 0.005].reset_index(drop=True); o.to_csv(fp, index=False); return o

def train9(arch, X, T, Yt, W, tr, un, seed_):
    """Yt: target probabilities, W: weights of the loss; each batch = 2/3 manual + 1/3 unlabelled"""
    torch.manual_seed(seed_); rng = np.random.default_rng(seed_); net = Multi([1], "effnet" if arch == "eff" else "resnet", False).to(dev); nb = len(tr) // BS; nu = BS // 2 if len(un) else 0
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=EP * nb)
    for ep in range(EP):
        net.train(); pm = rng.permutation(tr)
        for i in range(nb):
            b = pm[i * BS:(i + 1) * BS]; b = np.r_[b, rng.choice(un, nu)] if nu else b; v = [batch(X, T, b, "strong", rng, False)]
            with torch.autocast("cuda", dtype=torch.bfloat16): z, _ = net(v)
            ww = W[b]; loss = (-(Yt[b] * F.log_softmax(z.float(), 1)).sum(1) * ww).sum() / ww.sum(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
def pr9(net, X, T, idx):
    O = np.zeros((len(idx), len(LAB)), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 256): O[i:i + 256] = torch.softmax(net([batch(X, T, idx[i:i + 256], False, None, False)])[0].float(), 1).cpu().numpy()
    return O

if __name__ == "__main__":
    U = unlabelled(); print(U.groupby(["fold", "session"]).size().unstack(0).fillna(0).astype(int).to_string(), flush=True)
    a, ta, d, td = view("full"); a = a[:nM]; ta = ta[:nM]; fp = f"{W9}/full_u.pt"
    if not os.path.exists(fp): torch.save(images(min_win=0.100, pad=0.010, C=U), fp)
    xu, tu = torch.load(fp, weights_only=False); X = torch.cat([a, xu.to(dev)]); T = np.concatenate([ta, tu]); w.CACHE.clear(); uf = U.fold.values
    for arch in ARCH:
        Os, Ot = [], []
        for seed in (0, 1):
            t_ = time.time(); fo = f"{O9}/{arch}_s{seed}.npy"; O, OT = np.zeros((len(D), len(LAB)), np.float32), np.zeros((len(D), len(LAB)), np.float32)
            if not os.path.exists(fo):
                for k in range(3):
                    tr = np.where(~C.file.isin(hold[k]).values)[0]; un = nM + np.where(uf == k)[0]; te = np.where(D.fold == k)[0]
                    cnt = np.bincount(Y[tr], minlength=len(LAB)); cw = (cnt.max() / np.maximum(cnt, 1)) ** 0.5; Yt = torch.zeros((len(X), len(LAB)), device=dev); Yt[:nM] = torch.tensor(np.eye(len(LAB))[Y] * 0.95 + 0.05 / len(LAB), device=dev, dtype=torch.float32)
                    W = torch.ones(len(X), device=dev); W[:nM] = torch.tensor(cw[Y], device=dev, dtype=torch.float32)
                    ts = [train9(arch, X, T, Yt, W, tr, [], 5000 + 100 * seed + 10 * k + j) for j in range(2)]; q = np.mean([pr9(t, X, T, un) for t in ts], 0); OT[te] = np.mean([pr9(t, d, td, te) for t in ts], 0); del ts
                    Yt[un] = torch.tensor(q, device=dev); W[un] = torch.tensor(q @ cw, device=dev, dtype=torch.float32) * 0.5
                    st = train9(arch, X, T, Yt, W, tr, un, 6000 + 100 * seed + k); O[te] = pr9(st, d, td, te); del st
                np.save(fo, O); np.save(fo.replace(".npy", "_teacher2.npy"), OT)
            Os.append(np.load(fo)); Ot.append(np.load(fo.replace(".npy", "_teacher2.npy")))
            print(f"{arch} s{seed}: student {score(Os[-1], 0.7)}   mean of the 2 teachers {score(Ot[-1], 0.7)} ({(time.time() - t_) / 60:.1f} min)", flush=True)
        print(f"{arch}: mean of 2 students {score(np.mean(Os, 0), 0.7)}   4 teachers {score(np.mean(Ot, 0), 0.7)}", flush=True)
