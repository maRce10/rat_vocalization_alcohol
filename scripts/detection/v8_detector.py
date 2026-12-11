"""v8: can the DETECTOR (calls and pieces) be improved? Same 3 session folds as v3_oof.py, val recordings for checkpoint selection;
scored on the held-out training recordings. The test recordings are not loaded.
  seed2   same design as SqueakID, another seed (how much results change by chance)
  aug     stronger augmentation per example: pitch shift +-8 rows, gain, added background, hidden bands in time and frequency
  long    aug + twice the training steps
  res     ImageNet ResNet-18 as image encoder (full time resolution) + GRU, with aug
Usage: python v8_detector.py version ... -> output/v8_detector/summary.csv, {version}_fold{k}.pkl (frame probabilities)"""
import os, sys
VERS = sys.argv[1:]; sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "v3_oof.py")).read().replace('load(globals(), ("train", "val", "test"))', 'load(globals(), ("train", "val"))')
exec(src[:src.index("# manual sub-unit and call windows")]); exec(src[src.index("def train_detector("):src.index("def train_cnn(")].replace("train_detector(", "train_detector_v3("))
from sklearn.metrics import accuracy_score
OV = os.path.join(P, "output/v8_detector"); os.makedirs(OV, exist_ok=True); W8 = os.path.expanduser("~/perch_work/v8"); os.makedirs(W8, exist_ok=True)

class ResDet(nn.Module):
    """ResNet-18 with strides only in frequency: one vector per frame."""
    def __init__(self):
        super().__init__(); r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        w = r.conv1.weight.data.mean(1, keepdim=True) * 3; r.conv1 = nn.Conv2d(1, 64, 7, (2, 1), 3, bias=False); r.conv1.weight.data = w
        for l in (r.layer2, r.layer3): l[0].conv1.stride = (2, 1); l[0].downsample[0].stride = (2, 1)
        self.e = nn.Sequential(r.conv1, r.bn1, r.relu, nn.MaxPool2d((3, 3), (2, 1), 1), r.layer1, r.layer2, r.layer3)
        self.proj = nn.Linear(256 * 14, 256); self.gru = nn.GRU(256, 128, 2, batch_first=True, bidirectional=True, dropout=0.1); self.head = nn.Linear(256, 6)
    def forward(self, x):
        h = self.e((x.unsqueeze(1) - 0.1) / 0.2); B, C_, Fp, T = h.shape; h = self.proj(h.permute(0, 3, 1, 2).reshape(B, T, C_ * Fp)); h, _ = self.gru(torch.relu(h)); return self.head(h).permute(0, 2, 1)

def train8(kind, train_files, seed):
    torch.manual_seed(seed); r_ = np.random.default_rng(seed); steps = DET_STEPS * (2 if kind == "long" else 1)
    tsu = su[su["sound.files"].isin(train_files)]; ev = [(f, int(time_to_frame(s))) for f, s in zip(tsu["sound.files"], tsu.start)]; ln = np.array([spec[f].shape[1] for f in train_files], float)
    silent = {f: targ[f][0] == 0 for f in train_files}
    def batch():
        X = np.zeros((BS, NF, CROP), np.uint8); Yb = np.zeros((BS, 6, CROP), np.uint8); Nz = np.zeros((BS, NF, CROP), np.uint8)
        for b in range(BS):
            if r_.random() < 0.7: f, c = ev[r_.integers(len(ev))]; s0 = c - r_.integers(100, CROP - 100)
            else: f = train_files[r_.choice(len(ln), p=ln / ln.sum())]; s0 = r_.integers(0, spec[f].shape[1] - CROP)
            s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Yb[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
            for _ in range(10):                                             # background without calls, from another training recording
                g = train_files[r_.integers(len(train_files))]; a = int(r_.integers(0, spec[g].shape[1] - CROP))
                if silent[g][a:a + CROP].all(): Nz[b] = spec[g][:, a:a + CROP]; break
        x = torch.from_numpy(X).to(dev).float() / 255; z = torch.from_numpy(Nz).to(dev).float() / 255; y = torch.from_numpy(Yb).to(dev).float()
        x = torch.stack([torch.roll(x[b], int(r_.integers(-8, 9)), 0) for b in range(BS)]) * torch.empty(BS, 1, 1, device=dev).uniform_(0.7, 1.3)
        u = (torch.rand(BS, 1, 1, device=dev) < 0.5).float() * torch.empty(BS, 1, 1, device=dev).uniform_(0.5, 1.2); x = torch.maximum(x, z * u)
        for b in range(BS):
            if r_.random() < 0.5: a = int(r_.integers(0, NF - 16)); x[b, a:a + int(r_.integers(1, 16))] = 0
            if r_.random() < 0.5: a = int(r_.integers(0, CROP - 6)); x[b, :, a:a + int(r_.integers(1, 6))] = 0
        return x.clamp(0, 1), y
    net = (ResDet() if kind == "res" else Net()).to(dev); lr = 5e-4 if kind == "res" else 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps); best, state = -1, None
    for step in range(1, steps + 1):
        net.train(); x, y = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16): o = net(x)
        loss = Fn.binary_cross_entropy_with_logits(o.float(), y, pos_weight=POS_W); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if step % (steps // 6) == 0 and step >= steps // 2:
            vp = {f: pf(net, f) for f in files["val"]}; r, *_ = evaluate(vp, files["val"], thr_a, thr_o); sc = r["f1"] + r.get("subtype_acc_matched", 0)
            print(f"  step {step} val F1 {r['f1']:.3f} subtype {r.get('subtype_acc_matched', 0):.3f}", flush=True)
            if sc > best: best, state = sc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); return net
def pf(net, f): return predict_file(net, f, chunk=8192) if isinstance(net, ResDet) else predict_file(net, f)

def scores(P_, fl):
    pred = pd.concat([decode(P_[f], thr_a, thr_o).assign(**{"sound.files": f}) for f in fl], ignore_index=True); gt = gt_calls(fl).reset_index(drop=True); m = match(pred, gt)
    ip, ig = [a for a, _, _ in m], [b for _, b, _ in m]; st = np.array([rule(q) for q in pred.seq.values[ip]]); ok = st == gt.subtype.values[ig]
    return dict(recall=len(m) / len(gt), precision=len(m) / len(pred), f1=2 * len(m) / (len(gt) + len(pred)), same_pieces=np.mean(pred.seq.values[ip] == gt.seq.values[ig]), subtype_rule=ok.mean(), found_correct=ok.sum() / len(gt))

HO = [tr_split.flac[h].tolist() for _, h in folds]; ALL = sum(HO, []); PR = {}
def get(name):
    Q = {}
    for k, (tri, _) in enumerate(folds):
        fp = f"{W8}/{name}_fold{k}.pkl"
        if not os.path.exists(fp):
            t0 = time.time(); pt = os.path.join(V3, f"fold{k}_det.pt") if name == "squeakid" else f"{W8}/{name}_fold{k}.pt"; trf = tr_split.flac[tri].tolist()
            net = (ResDet() if name == "res" else Net()).to(dev)
            if os.path.exists(pt): net.load_state_dict(torch.load(pt))
            else: net = train_detector_v3(trf, 110 + k) if name == "seed2" else train8(name, trf, 210 + k); torch.save(net.state_dict(), pt)
            pickle.dump({f: pf(net, f).astype(np.float16) for f in HO[k] + files["val"]}, open(fp, "wb"), protocol=4); print(f"{name} fold {k} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        q = pickle.load(open(fp, "rb")); Q.update({f: q[f].astype(np.float32) for f in HO[k]})
    return Q
rows = []
for name in ["squeakid"] + VERS:
    PR[name] = get(name); rows.append({"version": name, **scores(PR[name], ALL)}); print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
    if len(PR) > 1:
        for cmb in ([["squeakid", name]] + ([list(PR)] if len(PR) > 2 else [])):
            Q = {f: np.mean([PR[n][f] for n in cmb], 0) for f in ALL}; rows.append({"version": "mean " + "+".join(cmb), **scores(Q, ALL)}); print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).round(4).to_csv(f"{OV}/summary.csv", index=False)
