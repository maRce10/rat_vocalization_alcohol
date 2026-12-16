"""v13: stronger networks for the call classifier, with the same protocol as v7_overnight.py (3 folds by session, scored on the
calls DETECTED by the program, sequence rule 0.7 / 0.3, 2 seeds; the test recordings are not read). Reference: 'full' (ResNet-18,
as in SqueakID) and 'full_eff' (EfficientNetV2-S) from v7_overnight.py.
  cnx   ConvNeXt-Tiny (ImageNet), with the same images and augmentation as 'full'
  ast   Audio Spectrogram Transformer pretrained on AudioSet (MIT/ast-finetuned-audioset-10-10-0.4593), fully fine-tuned.
        The audio is slowed down 16 times (15-120 kHz -> 0.9-7.5 kHz) and turned into 128 log-mel bands with 25 ms windows and a
        10 ms hop, as in its pretraining; 100 ms of real time -> 160 frames. The limits of the call enter as a second input map
        (its weights start at zero, so training starts from the pretrained model).
Usage: python v13_backbones.py cnx ast  -> output/v13_backbones/{version}_s{seed}.npy"""
import os, sys
V13 = sys.argv[1:]; sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v7_overnight import *
from transformers import ASTForAudioClassification, ASTConfig
from transformers.audio_utils import mel_filter_bank
O13 = os.path.join(P, "output/v13_backbones"); os.makedirs(O13, exist_ok=True)
AST_NAME, XE, NM, NA = "MIT/ast-finetuned-audioset-10-10-0.4593", 16, 128, 160
MANUAL = np.where((AUG.kind == "manual").values)[0]; assert (MANUAL == np.arange(nM)).all()

# ---------- ConvNeXt-Tiny on the images of 'full'
class CNX(nn.Module):
    def __init__(self):
        super().__init__(); self.b = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1"); self.b.classifier[2] = nn.Linear(768, len(LAB))
    def forward(self, s, m): return self.b((torch.cat([s, m, s], 1) - 0.3) / 0.3)

# ---------- AST on slowed-down log-mel spectrograms
def ast_images(CC, min_win=0.100, pad=0.010):
    fs = SR / XE; nfft, wl, hop = 512, int(round(0.025 * fs)), int(round(0.010 * fs))
    mel = torch.tensor(mel_filter_bank(num_frequency_bins=nfft // 2 + 1, num_mel_filters=NM, min_frequency=20, max_frequency=fs / 2, sampling_rate=fs,
                                       norm=None, mel_scale="kaldi", triangularize_in_mel_space=True), dtype=torch.float32, device=dev)
    w = torch.hann_window(wl, device=dev); X = torch.zeros((len(CC), 1, NM, NA), dtype=torch.float16); T = np.zeros((len(CC), 2), np.float32)
    for f, ix in CC.groupby("file").groups.items():
        x = sf.read(os.path.join(AUDIO_DIR, f), dtype="float32")[0]; x = torch.from_numpy(x if x.ndim == 1 else x[:, 0]).to(dev)
        for j, i in enumerate(ix):
            s, e = CC.start[i], CC.end[i]; win = max(min_win, e - s + pad); c = (s + e) / 2
            a, b = int((c - win / 2) * SR), int((c + win / 2) * SR); seg = torch.zeros(b - a, device=dev); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
            S = torch.stft(seg * 32768, nfft, hop, wl, window=w, center=True, pad_mode="constant", return_complex=True).abs() ** 2
            m = torch.log((mel.T @ S).clamp_min(1.192e-7))
            X[CC.index.get_loc(i)] = F.interpolate(m[None, None], (NM, NA), mode="bilinear", align_corners=False)[0].cpu()
            T[CC.index.get_loc(i)] = (s - (c - win / 2)) / win, (e - (c - win / 2)) / win
    return X, T

def ast_view():
    if "ast" not in CACHE:
        fp = os.path.expanduser("~/perch_work/v13_ast.pt")
        if not os.path.exists(fp):
            t = time.time(); a, ta = ast_images(AUG.iloc[:nM]); d, td = ast_images(D); torch.save((a, ta, d, td), fp); print(f"ast images {(time.time() - t) / 60:.1f} min", flush=True)
        a, ta, d, td = torch.load(fp, weights_only=False); mu, sd = a.float().mean().item(), a.float().std().item()   # as AST: mean 0, sd 0.5
        CACHE["ast"] = (((a.float() - mu) / (2 * sd)).half().to(dev), ta, ((d.float() - mu) / (2 * sd)).half().to(dev), td)
    return CACHE["ast"]

def ast_batch(X, T, idx, aug, rng):
    s = X[idx].float(); n = len(idx); cols = torch.arange(NA, device=dev).view(1, -1).float()
    t0 = torch.from_numpy(T[idx, 0] * (NA - 1)).to(dev).view(-1, 1); t1 = torch.from_numpy(T[idx, 1] * (NA - 1)).to(dev).view(-1, 1)
    if aug: t0 = t0 + torch.randint(-4, 5, (n, 1), device=dev); t1 = t1 + torch.randint(-4, 5, (n, 1), device=dev)
    m = ((cols >= t0.floor()) & (cols <= t1.ceil())).float()[:, None, None].expand(n, 1, NM, NA)
    if aug:
        dt, df = int(rng.integers(-6, 7)), int(rng.integers(-3, 4)); s = torch.roll(s, (df, dt), (2, 3)); m = torch.roll(m, dt, 3)
        th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = 0.85 + 0.3 * torch.rand(n, device=dev); th[:, 1, 1] = 0.94 + 0.12 * torch.rand(n, device=dev)
        x = F.grid_sample(torch.cat([s, m], 1), F.affine_grid(th, (n, 2, NM, NA), align_corners=False), align_corners=False, padding_mode="border"); s, m = x[:, :1], (x[:, 1:] > 0.5).float()
        s = s + 0.15 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5) + torch.randn_like(s) * 0.05 * torch.rand(n, 1, 1, 1, device=dev)   # level, noise
        keep = torch.ones(n, 1, NM, NA, device=dev)
        for i in range(n):
            a = int(rng.integers(0, NM - 12)); keep[i, :, a:a + int(rng.integers(0, 12))] = 0; b = int(rng.integers(0, NA - 8)); keep[i, :, :, b:b + int(rng.integers(0, 8))] = 0
        s = s * keep
    return s, m

class AST(nn.Module):
    def __init__(self):
        super().__init__(); pre = ASTForAudioClassification.from_pretrained(AST_NAME)
        cfg = ASTConfig.from_pretrained(AST_NAME, max_length=NA, num_labels=len(LAB)); self.m = ASTForAudioClassification(cfg)
        sd = {k: v for k, v in pre.state_dict().items() if not k.startswith("classifier.dense")}
        pe = sd["audio_spectrogram_transformer.embeddings.position_embeddings"]; nf, nt = self.m.audio_spectrogram_transformer.embeddings.get_shape(cfg)
        g = pe[:, 2:].reshape(1, 12, 101, -1).permute(0, 3, 1, 2); g = F.interpolate(g, (nf, nt), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(1, nf * nt, -1)
        sd["audio_spectrogram_transformer.embeddings.position_embeddings"] = torch.cat([pe[:, :2], g], 1)
        miss = self.m.load_state_dict(sd, strict=False); assert set(miss.missing_keys) == {"classifier.dense.weight", "classifier.dense.bias"}, miss
        self.mproj = nn.Conv2d(1, cfg.hidden_size, 16, (cfg.frequency_stride, cfg.time_stride)); nn.init.zeros_(self.mproj.weight); nn.init.zeros_(self.mproj.bias)
    def forward(self, s, m):
        a = self.m.audio_spectrogram_transformer; e = a.embeddings; B = len(s)
        p = (e.patch_embeddings.projection(s) + self.mproj(m)).flatten(2).transpose(1, 2)
        h = torch.cat([e.cls_token.expand(B, -1, -1), e.distillation_token.expand(B, -1, -1), p], 1) + e.position_embeddings; h = e.dropout(h)
        
        for l in a.layers: h = l(h, None)
        h = a.layernorm(h); return self.m.classifier((h[:, 0] + h[:, 1]) / 2)

# ---------- training and prediction (loss, class weights and schedule as fit7 in v7_overnight.py)
SPEC = {"cnx": dict(net=CNX, lr=2e-4), "ast": dict(net=AST, lr=5e-5)}
def get(kind, idx, aug, rng, det):
    if kind == "ast": v = ast_view(); return ast_batch(v[2], v[3], idx, aug, rng) if det else ast_batch(v[0], v[1], idx, aug, rng)
    v = view("full"); return batch(v[2], v[3], idx, False, None, False) if det else batch(v[0], v[1], idx, "strong" if aug else False, rng, False)

def fit13(kind, tr, seed_):
    torch.manual_seed(seed_); rng = np.random.default_rng(seed_); net = SPEC[kind]["net"]().to(dev); y = AUG.y.values; yg = torch.tensor(y, device=dev)
    cnt = np.bincount(y[tr], minlength=len(LAB)); w = torch.tensor((cnt.max() / np.maximum(cnt, 1)) ** 0.5, device=dev, dtype=torch.float32)
    lr = SPEC[kind]["lr"]; opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4 if kind == "ast" else 0.05); nb = len(tr) // BS
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=EP * nb)
    for ep in range(EP):
        net.train(); perm = rng.permutation(tr)
        for i in range(nb):
            b = perm[i * BS:(i + 1) * BS]; s, m = get(kind, b, True, rng, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(s, m); tg = F.one_hot(yg[b], len(LAB)).float() * 0.95 + 0.05 / len(LAB); ww = w[yg[b]]
                loss = (-(tg * F.log_softmax(z.float(), 1)).sum(1) * ww).sum() / ww.sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
    return net.eval()

def pred13(net, kind, idx):
    O = np.zeros((len(idx), len(LAB)), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 256): b = idx[i:i + 256]; O[i:i + 256] = torch.softmax(net(*get(kind, b, False, None, True)).float(), 1).cpu().numpy()
    return O

if __name__ == "__main__":
    for name in V13:
        t_ = time.time(); Os = []
        for seed in (0, 1):
            fo = f"{O13}/{name}_s{seed}.npy"
            if not os.path.exists(fo):
                O = np.zeros((len(D), len(LAB)), np.float32)
                for k in range(3):
                    tr = MANUAL[~AUG.file.isin(hold[k]).values[MANUAL]]; net = fit13(name, tr, 2000 + 100 * seed + k)
                    te = np.where(D.fold == k)[0]; O[te] = pred13(net, name, te); del net; torch.cuda.empty_cache()
                    print(f"  {name} s{seed} fold {k} done ({(time.time() - t_) / 60:.1f} min)", flush=True)
                np.save(fo, O)
            Os.append(np.load(fo)); print(f"{name} s{seed}: classifier {score(Os[-1], 1.0)}   with rule {score(Os[-1], 0.7)}  ({(time.time() - t_) / 60:.1f} min)", flush=True)
        print(f"{name} mean of 2: with rule {score(np.mean(Os, 0), 0.7)}", flush=True)
