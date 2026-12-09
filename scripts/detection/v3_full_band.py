"""Frame detectors (classification pipeline) retrained on train + val with a band-pass input (30-115 kHz: rows outside
the frequency range of the training 50-kHz calls set to 0), as the light detector. 4 seeds, same schedule as the
full models (v3_full.py); the sub-unit and call CNNs are unchanged. Output: ~/perch_work/v3/fullband{k}_det.pt"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
exec(open(os.path.join(HERE, "v3_oof.py")).read())
BAND = (30.0, 115.0); rf = row_to_freq(np.arange(NF)); OUT_ROWS = (rf < BAND[0]) | (rf > BAND[1])
for f in spec: spec[f][OUT_ROWS] = 0
print("band-pass rows set to 0:", OUT_ROWS.sum(), flush=True)
TRV = files["train"] + files["val"]
def train_detector_full(train_files, seed):
    torch.manual_seed(seed); r_ = np.random.default_rng(seed)
    tsu = su[su["sound.files"].isin(train_files)]
    ev = [(f, int(time_to_frame(s))) for f, s in zip(tsu["sound.files"], tsu.start)]
    ln = np.array([spec[f].shape[1] for f in train_files], float)
    def batch():
        X = np.zeros((BS, NF, CROP), np.uint8); Yb = np.zeros((BS, 6, CROP), np.uint8)
        for b in range(BS):
            if r_.random() < 0.7:
                f, c = ev[r_.integers(len(ev))]; s0 = c - r_.integers(100, CROP - 100)
            else:
                f = train_files[r_.choice(len(ln), p=ln / ln.sum())]; s0 = r_.integers(0, spec[f].shape[1] - CROP)
            s0 = int(np.clip(s0, 0, spec[f].shape[1] - CROP)); X[b], Yb[b] = spec[f][:, s0:s0 + CROP], targ[f][:, s0:s0 + CROP]
        x = torch.from_numpy(X).to(dev).float() / 255; y = torch.from_numpy(Yb).to(dev).float()
        x = torch.roll(x, int(r_.integers(-4, 5)), 1) * torch.empty(BS, 1, 1, device=dev).uniform_(0.8, 1.2)
        return x.clamp(0, 1), y
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=DET_STEPS)
    for step in range(1, DET_STEPS + 1):
        net.train(); x, y = batch()
        loss = Fn.binary_cross_entropy_with_logits(net(x), y, pos_weight=POS_W)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
    return net

for k in range(4):
    pth = os.path.join(V3, f"fullband{k}_det.pt")
    if os.path.exists(pth): continue
    t0 = time.time(); det = train_detector_full(TRV, 100 + k); torch.save(det.state_dict(), pth); del det; torch.cuda.empty_cache()
    print(f"band-pass detector {k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
