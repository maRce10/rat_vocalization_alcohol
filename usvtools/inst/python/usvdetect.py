"""usvdetect: automatic detection and subtype classification of rat 50-kHz ultrasonic vocalizations (USVs).

Self-contained inference module (no training data needed) used by the R package usvtools.
Pipeline (per recording, 250 kHz wav / flac):
  1. frame detector (CNN + GRU on the 250 kHz spectrogram, 1.024-ms frames, 15-120 kHz) -> sub-units,
     joined into calls (< 5 ms apart) and split at onset peaks
  2. sub-unit CNN (ResNet18 with a time mask) averaged with the detector class probabilities -> flat / trill / complex
  3. call CNN (ResNet18 on the whole call) fused with the sub-unit sequence rule (0.7 / 0.3) -> 8 subtypes
Ensemble: all model sets in the model folder are applied and their probabilities averaged.
"""
import os, glob, json, time
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn
from scipy.signal import stft
from scipy.ndimage import zoom, maximum_filter1d, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
SR, NFFT, HOP = 250000, 512, 256
HOP_S = HOP / SR
_freqs = np.fft.rfftfreq(NFFT, 1 / SR)
FSEL = (_freqs >= 15000) & (_freqs <= 120000)
NF = int(FSEL.sum())
GAP_FR = 0.005 / HOP_S
THR_A, THR_O, FUSION_W = 0.6, 0.6, 0.7
_rl = json.load(open(os.path.join(HERE, "rule_lookup.json")))
CLASSES, LAB, LOOKUP = _rl["classes"], _rl["subtypes"], _rl["lookup"]
LAB_ES = {"complex": "complex", "complex.flat": "complex-flat", "complex.trills": "complex-trills", "flat": "flat",
          "step.flat": "step-flat", "step.flat.trills": "step-flat trills", "step.trills.trills": "step-trills trills", "trill": "trill"}


def time_to_frame(t): return (np.asarray(t) * SR - NFFT / 2) / HOP
def frame_to_time(k): return (np.asarray(k) * HOP + NFFT / 2) / SR


def fallback(seq):
    u = seq.split("-")
    if len(u) == 1: return u[0]
    if "complex" in u: return "complex.trills" if u.count("trill") >= u.count("flat") else "complex.flat"
    if "flat" in u and "trill" in u: return "step.flat.trills"
    return "step.flat" if u[0] == "flat" else "step.trills.trills"
def rule(seq): return LOOKUP.get(seq, fallback(seq))


# ---------------- models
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
    def forward(self, x):
        h = self.cnn(x.unsqueeze(1)); B, C, Fp, T = h.shape
        h = self.proj(h.permute(0, 3, 1, 2).reshape(B, T, C * Fp)); h, _ = self.gru(torch.relu(h))
        return self.head(h).permute(0, 2, 1)


class _Block(nn.Module):
    """ResNet basic block; same layer names as torchvision.models.resnet.BasicBlock (so the saved weights load)"""
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(o); self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(o)
        self.downsample = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o)) if stride != 1 or i != o else None
    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x))); h = self.bn2(self.conv2(h))
        return self.relu(h + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """torchvision.models.resnet18 (weights=None) with a k-class head, written out so the program does not need
    torchvision (its compiled operators break in the PyInstaller build). Identical layers and parameter names."""
    def __init__(self, k):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64); self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(_Block(64, 64, 1), _Block(64, 64, 1))
        self.layer2 = nn.Sequential(_Block(64, 128, 2), _Block(128, 128, 1))
        self.layer3 = nn.Sequential(_Block(128, 256, 2), _Block(256, 256, 1))
        self.layer4 = nn.Sequential(_Block(256, 512, 2), _Block(512, 512, 1))
        self.avgpool = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(512, k)
    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def resnet(k):
    return ResNet18(k)


def _load(net, path, dev):
    sd = torch.load(path, map_location="cpu")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return net.to(dev).eval()


def find_model_sets(model_dir):
    """model sets = files <name>_det.pt with matching <name>_sub.pt and <name>_call.pt"""
    sets = []
    for d in sorted(glob.glob(os.path.join(model_dir, "*_det.pt"))):
        b = d[:-len("_det.pt")]
        if os.path.exists(b + "_sub.pt") and os.path.exists(b + "_call.pt"): sets.append((d, b + "_sub.pt", b + "_call.pt"))
    return sets


class Detector:
    sub = None                                             # optional callback(fraction 0-1 of the current recording)

    def _tick(self, frac):
        if self.sub:
            try: self.sub(min(max(frac, 0.0), 1.0))
            except Exception: pass

    def __init__(self, model_dir, n_models=None, device="auto", threads=None):
        if device == "auto": device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = device
        if threads: torch.set_num_threads(int(threads))
        sets = find_model_sets(model_dir)
        if not sets: raise FileNotFoundError(f"no model sets (*_det.pt, *_sub.pt, *_call.pt) in {model_dir}")
        if n_models: sets = sets[:int(n_models)]
        self.dets = [_load(Net(), d, device) for d, _, _ in sets]
        self.subs = [_load(resnet(3), s, device) for _, s, _ in sets]
        self.calls = [_load(resnet(len(LAB)), c, device) for _, _, c in sets]
        self.n_sets = len(sets)
        bj = os.path.join(model_dir, "detector_band.json")   # band-pass of the frame detector input (if the detectors were trained with it)
        lo, hi = json.load(open(bj))["band_khz"] if os.path.exists(bj) else (0, 1e9)
        f = _freqs[FSEL][::-1] / 1000; self.out_rows = (f < lo) | (f > hi)

    # ---- detector
    def spectrogram(self, x):
        """dB spectrogram minus the median of each frequency row in 60-s blocks, 0-40 dB -> uint8 (computed per block)"""
        block = int(round(60 / HOP_S)); T = (len(x) - NFFT) // HOP + 1; out = np.zeros((NF, max(T, 0)), np.uint8)
        win = torch.hann_window(NFFT, device=self.dev); fsel = torch.from_numpy(FSEL).to(self.dev)
        for b in range(0, T, block):
            nb = min(block, T - b); seg = torch.from_numpy(x[b * HOP:(b + nb - 1) * HOP + NFFT]).to(self.dev)
            S = torch.stft(seg, NFFT, HOP, window=win, center=False, return_complex=True)[fsel]
            db = 20 * torch.log10(S.abs() + 1e-10); db -= db.median(1, keepdim=True).values
            out[:, b:b + nb] = (db.clamp(0, 40) * (255 / 40)).to(torch.uint8).flip(0).cpu().numpy()
        return out

    @torch.no_grad()
    def frame_probs(self, s, chunk=32768, margin=1024, span=(0.05, 0.6)):
        T = s.shape[1]; out = np.zeros((6, T), np.float32); n = len(self.dets) * max(1, -(-T // chunk)); k = 0
        for net in self.dets:
            for a in range(0, T, chunk):
                k += 1; self._tick(span[0] + (span[1] - span[0]) * k / n)
                lo, hi = max(a - margin, 0), min(a + chunk + margin, T)
                x = torch.from_numpy(s[:, lo:hi]).to(self.dev).float().unsqueeze(0) / 255
                p = torch.sigmoid(net(x).float())[0].cpu().numpy()
                out[:, a:min(a + chunk, T)] += p[:, a - lo:a - lo + min(chunk, T - a)]
        return out / len(self.dets)

    @staticmethod
    def decode_units(p):
        act = median_filter(p[0], 3) > THR_A
        d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        keep = (en - st) >= 3; st, en = st[keep], en[keep]; calls = []
        for a, b in zip(st, en):
            if calls and a - calls[-1][1] < GAP_FR: calls[-1][1] = b
            else: calls.append([a, b])
        on = p[4]; peaks = (on > THR_O) & (on == maximum_filter1d(on, 7)); rows = []
        for k, (a, b) in enumerate(calls):
            bnd = [j for j in np.where(peaks[max(a - 2, 0):b - 2])[0] + max(a - 2, 0)]
            bnd = sorted(set([a] + [j for j in bnd if j - a >= 4])); bnd = [j for i, j in enumerate(bnd) if i == 0 or j - bnd[i - 1] >= 4]
            edges = bnd + [b]
            for i in range(len(bnd)):
                e0, e1 = edges[i], max(edges[i + 1], edges[i] + 1)
                rows.append(dict(call=k, call_start=frame_to_time(a) - HOP_S / 2, call_end=frame_to_time(b - 1) + HOP_S / 2,
                                 start=frame_to_time(e0) - HOP_S / 2, end=frame_to_time(e1 - 1) + HOP_S / 2,
                                 **{f"det_p_{c}": p[1 + j, e0:e1].mean() for j, c in enumerate(CLASSES)}))
        return pd.DataFrame(rows)

    # ---- CNN windows (128-sample hop spectrogram around each sound)
    @staticmethod
    def windows(x, starts, ends, min_win, nt, pad):
        hop = 128; fq = np.fft.rfftfreq(NFFT, 1 / SR); fs_ = (fq >= 15000) & (fq <= 120000); nf = int(fs_.sum())
        imgs = np.zeros((len(starts), nf, nt), np.float16); tb = np.zeros((len(starts), 2), np.float32)
        for i, (s, e) in enumerate(zip(starts, ends)):
            win = max(min_win, e - s + pad); c = (s + e) / 2
            a, b = int((c - win / 2) * SR), int((c + win / 2) * SR)
            seg = np.zeros(b - a, np.float32); lo, hi = max(a, 0), min(b, len(x)); seg[lo - a:hi - a] = x[lo:hi]
            _, _, S = stft(seg, fs=SR, nperseg=NFFT, noverlap=NFFT - hop, boundary=None, padded=False)
            db = 20 * np.log10(np.abs(S[fs_]) + 1e-10); db -= np.median(db, axis=1, keepdims=True); db = np.clip(db, 0, 40) / 40
            db = zoom(db, (1, nt / db.shape[1]), order=1)[:, :nt]
            if db.shape[1] < nt: db = np.pad(db, ((0, 0), (0, nt - db.shape[1])))
            imgs[i] = db[::-1]; tb[i] = [(s - (c - win / 2)) / win, (e - (c - win / 2)) / win]
        return imgs, tb

    @torch.no_grad()
    def cnn_probs(self, nets, X, T, bs=256, span=None):
        out = 0; n = len(nets) * max(1, -(-len(X) // bs)); k = 0
        for net in nets:
            o = []
            for i in range(0, len(X), bs):
                k += 1
                if span: self._tick(span[0] + (span[1] - span[0]) * k / n)
                s = torch.from_numpy(X[i:i + bs]).to(self.dev).float(); n, _, nt = s.shape
                cols = torch.arange(nt, device=self.dev).view(1, -1).float()
                t0 = torch.from_numpy(T[i:i + bs, 0] * (nt - 1)).to(self.dev).view(-1, 1); t1 = torch.from_numpy(T[i:i + bs, 1] * (nt - 1)).to(self.dev).view(-1, 1)
                m = ((cols >= t0.floor()) & (cols <= t1.ceil())).float().unsqueeze(1).expand(n, s.shape[1], nt)
                o.append(torch.softmax(net((torch.stack([s, m, s], 1) - 0.3) / 0.3), 1).cpu().numpy())
            out = out + np.concatenate(o)
        return out / len(nets)

    def process(self, path, max_seconds=None, fmt=None):
        """returns (calls, subunits) data frames for one recording"""
        x = _read(path, max_seconds, **(fmt or {})); sp = self.spectrogram(x); sp[self.out_rows] = 0
        u = self.decode_units(self.frame_probs(sp))
        if len(u) == 0: return None, None
        Iu, Tu = self.windows(x, u.start.values, u.end.values, min_win=0.100, nt=196, pad=0.010)
        self._tick(0.62); pc = self.cnn_probs(self.subs, Iu, Tu, span=(0.62, 0.8))
        pdt = u[[f"det_p_{c}" for c in CLASSES]].values; pa = (pdt / pdt.sum(1, keepdims=True) + pc) / 2
        u["subunit_type"] = np.array(CLASSES)[pa.argmax(1)]
        for j, c in enumerate(CLASSES): u[f"p_{c}"] = pa[:, j]
        c = u.groupby("call").agg(start=("call_start", "first"), end=("call_end", "first"), n_subunits=("start", "size"),
                                  sequence=("subunit_type", "-".join)).reset_index()
        c["rule_subtype"] = c.sequence.map(rule)
        Ik, Tk = self.windows(x, c.start.values, c.end.values, min_win=0.200, nt=256, pad=0.020)
        pk = self.cnn_probs(self.calls, Ik, Tk, span=(0.82, 1.0))
        R = np.stack([(c.rule_subtype == l).values for l in LAB], 1).astype(float)
        pf = FUSION_W * pk + (1 - FUSION_W) * R
        c["subtype"] = np.array(LAB)[pf.argmax(1)]; c["confidence"] = pf.max(1)
        return c, u[["call", "start", "end", "subunit_type"] + [f"p_{k}" for k in CLASSES]]


# ---------------- light detector of whole calls (detection only, no subtypes)
class LightNet(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.b1, self.b2, self.b3, self.b4 = blk(1, 8), blk(8, 16), blk(16, 32), blk(32, 64)
        self.proj = nn.Linear(64 * (NF // 16), 128)
        self.gru = nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.fine = nn.Sequential(nn.Conv1d(128 + 16, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 3, 5, padding=2))
    def forward(self, x):
        F_ = torch.nn.functional; T = x.shape[2]; h1 = self.b1(x.unsqueeze(1))
        sk = torch.cat([h1.mean(2), h1.amax(2)], 1)
        h = self.b2(F_.max_pool2d(h1, (2, 2))); h = self.b3(F_.max_pool2d(h, (2, 2)))
        h = self.b4(F_.max_pool2d(h, (2, 1))); h = F_.max_pool2d(h, (2, 1))
        B, C, Fp, Tq = h.shape
        h = torch.relu(self.proj(h.permute(0, 3, 1, 2).reshape(B, Tq, C * Fp))); h, _ = self.gru(h)
        h = F_.interpolate(h.permute(0, 2, 1), size=T, mode="linear", align_corners=False)
        return self.fine(torch.cat([h, sk], 1))


CALL_MODELS = {"50": "detector_liviano", "22": "contador_22khz"}   # file prefix of the light detector of each call type
CALL_BAND_HZ = {"50": (20000, 110000), "22": (15000, 35000)}       # Low / High Freq of the Raven boxes


class CallDetector(Detector):
    """detection only: light detector of whole calls (files <prefix>*.pt + <prefix>.json in the model folder;
    prefix detector_liviano for 50-kHz calls, contador_22khz for 22-kHz calls)"""
    def __init__(self, model_dir, device="auto", threads=None, call_type="50", bedding=None):
        if device == "auto": device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = device
        if threads: torch.set_num_threads(int(threads))
        pre = CALL_MODELS[str(call_type)]
        mps = sorted(glob.glob(os.path.join(model_dir, pre + "*.pt")))
        if not mps: raise FileNotFoundError(f"no está el detector de VUS de {call_type} kHz ({pre}*.pt) en {model_dir}")
        self.nets = [_load(LightNet(), mp, device) for mp in mps]; self.n_sets = len(self.nets)
        th = json.load(open(os.path.join(model_dir, pre + ".json")))
        self.thr_a, self.thr_o, self.conf = th["thr_activity"], th["thr_onset"], th.get("conf", 0)
        band = th.get("band_khz") or [0, 1e9]                 # null: whole spectrogram (15-120 kHz)
        f = _freqs[FSEL][::-1] / 1000                         # spectrogram rows, high frequencies on top
        self.out_rows = (f < band[0]) | (f > band[1])
        self.rf_khz = f; lo, hi = CALL_BAND_HZ[str(call_type)]
        self.inb = (f >= 25) if str(call_type) == "50" else ((f >= lo / 1000) & (f <= hi / 1000))
        self.offb = ~self.inb if str(call_type) == "50" else (f > 40)
        v = th.get("verifier")                                # false-positive filter (scripts/detection/v5_verifier.py)
        self.verifier = v if (v and not (v.get("apply_when") == "no_bedding" and bedding)) else None

    @torch.no_grad()
    def call_probs(self, s, chunk=32768, margin=1024):
        T = s.shape[1]; out = np.zeros((3, T), np.float32); n = max(1, -(-T // chunk))
        for k, a in enumerate(range(0, T, chunk)):
            self._tick(0.05 + 0.95 * (k + 1) / n)
            lo, hi = max(a - margin, 0), min(a + chunk + margin, T)
            x = torch.from_numpy(s[:, lo:hi]).to(self.dev).float().unsqueeze(0) / 255
            for net in self.nets:
                p = torch.sigmoid(net(x))[0].cpu().numpy(); out[:, a:min(a + chunk, T)] += p[:, a - lo:a - lo + min(chunk, T - a)]
        return out / len(self.nets)

    VFEATS = ["dur_ms", "p_mean", "p_max", "p_min", "p_std", "on_max", "off_max", "amp_mean", "amp_max", "amp_std",
              "pf_mean", "pf_std", "pf_range", "pf_slope", "pf_jump", "ctx_amp", "snr", "ctx_p", "entropy", "bw_khz",
              "offband", "n_2s", "gap_prev", "gap_next"]

    def call_features(self, p, S, c):
        """measurements of each detection used by the false-positive filter (same as v5_verifier.py)"""
        T = S.shape[1]; rows = []; rfb = self.rf_khz[self.inb]; Sb = S[self.inb]
        a_ = np.clip(np.round(time_to_frame(c.start.values)).astype(int), 0, T - 1); b_ = np.clip(np.round(time_to_frame(c.end.values)).astype(int), a_ + 1, T)
        st = c.start.values
        for i, (a, b) in enumerate(zip(a_, b_)):
            X = S[:, a:b].astype(np.float32); Xb = X[self.inb]; fm = Xb.max(0); pk = rfb[Xb.argmax(0)]; pr = p[0, a:b]
            ctx = np.r_[np.arange(max(a - 150, 0), max(a - 20, 0)), np.arange(min(b + 20, T), min(b + 150, T))]
            ctx_amp = np.median(Sb[:, ctx].max(0)) if len(ctx) else fm.mean()
            ms = Xb.mean(1); q = ms - ms.min() + 1e-6; q /= q.sum()
            rows.append([(b - a) * HOP_S * 1000, pr.mean(), pr.max(), pr.min(), pr.std(),
                         p[1, max(a - 3, 0):a + 4].max(), p[2, max(b - 4, 0):b + 3].max(),
                         fm.mean() / 255, fm.max() / 255, fm.std() / 255,
                         pk.mean(), pk.std(), pk.max() - pk.min(), np.polyfit(np.arange(len(pk)), pk, 1)[0] if len(pk) > 1 else 0.0,
                         np.median(np.abs(np.diff(pk))) if len(pk) > 1 else 0.0,
                         ctx_amp / 255, (fm.mean() - ctx_amp) / 255, p[0, ctx].mean() if len(ctx) else 0.0,
                         -(q * np.log(q)).sum() / np.log(len(q)), (ms > ms.max() - 15).sum() * np.abs(np.diff(rfb)).mean(),
                         (X[self.offb].max(0).mean() - fm.mean()) / 255,
                         ((st > st[i] - 2) & (st < st[i] + 2)).sum() - 1,
                         min(st[i] - st[i - 1], 10) if i > 0 else 10.0, min(st[i + 1] - st[i], 10) if i < len(st) - 1 else 10.0])
        return pd.DataFrame(rows, columns=self.VFEATS)

    def verify(self, p, S, c):
        """false-positive filter: logistic regression on the measurements of each detection; keeps p >= threshold"""
        v = self.verifier; F = self.call_features(p, S, c)[v["features"]].values
        z = ((F - np.array(v["mean"])) / np.array(v["scale"])) @ np.array(v["coef"]) + v["intercept"]
        return c[1 / (1 + np.exp(-z)) >= v["threshold"]].reset_index(drop=True)

    def decode_calls(self, p, S=None):
        act = median_filter(p[0], 3) > self.thr_a
        d = np.diff(np.r_[0, act.astype(np.int8), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        keep = (en - st) >= 3; st, en = st[keep], en[keep]; segs = []
        for a, b in zip(st, en):
            if segs and a - segs[-1][1] < GAP_FR: segs[-1][1] = b
            else: segs.append([a, b])
        on = p[1]; pk = np.where((on > self.thr_o) & (on == maximum_filter1d(on, 9)))[0]; out = []
        for a, b in segs:
            edges = [a] + [k for k in pk if a + 8 <= k <= b - 8] + [b]
            for i in range(len(edges) - 1): out.append((frame_to_time(edges[i]) - HOP_S / 2, frame_to_time(edges[i + 1] - 1) + HOP_S / 2))
        c = pd.DataFrame(out, columns=["start", "end"])
        if len(c) and self.verifier is not None and S is not None: return self.verify(p, S, c)
        if len(c) and self.conf > 0:                      # confidence filter: mean activity probability of each detection
            a = np.clip(np.round(time_to_frame(c.start)).astype(int), 0, p.shape[1] - 1); b = np.clip(np.round(time_to_frame(c.end)).astype(int), a + 1, p.shape[1])
            c = c[np.array([p[0, i:j].mean() for i, j in zip(a, b)]) >= self.conf].reset_index(drop=True)
        return c

    def process(self, path, max_seconds=None, fmt=None):
        x = _read(path, max_seconds, **(fmt or {})); s = self.spectrogram(x); s0 = s.copy() if (self.verifier is not None and self.out_rows.any()) else s; s[self.out_rows] = 0      # band-pass (if the detector was trained with one)
        c = self.decode_calls(self.call_probs(s), s0)
        return (c if len(c) else None), None


AUDIO_EXT = (".wav", ".flac", ".aif", ".aiff", ".w64", ".rf64")
MIN_SR = 150000          # lowest sampling rate accepted for resampling (Nyquist 75 kHz)
FULL_BAND_SR = 230000    # below this, part of the 30-115 kHz band used by the models is missing


def _resample(x, sr):
    """polyphase resampling to 250 kHz in 60-s blocks (exact block boundaries, low memory)"""
    from fractions import Fraction
    from scipy.signal import resample_poly
    fr = Fraction(SR, int(sr)).limit_denominator(10000); up, down = fr.numerator, fr.denominator
    blk = down * max(1, int(60 * sr) // down); pad = down * int(np.ceil(256 / down)); out = []  # block and pad multiples of down -> exact sample alignment
    for a in range(0, len(x), blk):
        b = min(a + blk, len(x)); a0, b0 = max(0, a - pad), min(len(x), b + pad)
        y = resample_poly(x[a0:b0], up, down)
        i0 = (a - a0) * up // down; out.append(y[i0:i0 + int(np.ceil((b - a) * up / down))])
    return np.concatenate(out).astype(np.float32)


def audio_format(path):
    """sampling rate, channels, duration and format of a recording (and whether it can be analyzed as is)"""
    i = sf.info(path)
    return {"archivo": os.path.basename(path), "frecuencia_Hz": i.samplerate, "canales": i.channels, "duracion_s": round(i.duration, 3),
            "formato": f"{i.format} {i.subtype}", "listo_para_analizar": i.samplerate == SR}


def _read(path, max_seconds=None, resample=False, channel=1):
    """read a recording as a mono float32 signal at 250 kHz.
    channel: 1-based channel to use, or "mean" (average of all channels); ignored for mono files.
    resample: if True, recordings at other sampling rates (>= 150 kHz) are resampled to 250 kHz; if False they are rejected."""
    info = sf.info(path)
    if info.samplerate != SR:
        if not resample: raise ValueError(f"{os.path.basename(path)}: {info.samplerate} Hz (se requiere 250000 Hz; active el ajuste automático de formato)")
        if info.samplerate < MIN_SR: raise ValueError(f"{os.path.basename(path)}: {info.samplerate} Hz es muy baja (mínimo {MIN_SR} Hz para remuestrear)")
    frames = int(max_seconds * info.samplerate) if max_seconds else -1
    x, _ = sf.read(path, dtype="float32", frames=frames, always_2d=True)
    if x.shape[1] == 1: x = x[:, 0]                       # mono: the channel option does not apply
    elif channel == "mean": x = x.mean(1)
    else:
        ch = int(channel)
        if ch < 1 or ch > x.shape[1]: raise ValueError(f"{os.path.basename(path)}: tiene {x.shape[1]} canal(es); no existe el canal {ch}")
        x = x[:, ch - 1]
    x = np.ascontiguousarray(x)
    return _resample(x, info.samplerate) if info.samplerate != SR else x


def format_note(path, resample=False, channel=1):
    """one row describing how a recording was read (for ajustes_de_formato.csv)"""
    d = audio_format(path); notes = []
    if d["frecuencia_Hz"] != SR and resample:
        notes.append(f"remuestreada de {d['frecuencia_Hz']} a {SR} Hz")
        if d["frecuencia_Hz"] < FULL_BAND_SR: notes.append(f"sin información por encima de {d['frecuencia_Hz'] // 2000} kHz: pueden perderse llamadas muy agudas")
    if d["canales"] > 1: notes.append("promedio de los canales" if channel == "mean" else f"canal {channel} de {d['canales']}")
    d["ajuste"] = "; ".join(notes) if notes else "ninguno"
    return d


def convert(files, out_dir, channel=1, progress=None):
    """write copies of the recordings as 250 kHz, mono, 16-bit FLAC (to homogenize the sampling rate, or to check them
    in Raven or other programs). Originals are never modified. Subfolders below the common folder of the recordings are
    kept, so recordings with the same name in different folders do not overwrite each other.
    Returns a table with the original format of each file and the result (also written to conversion.csv)."""
    os.makedirs(out_dir, exist_ok=True); rows = []; files = [os.path.abspath(f) for f in files]
    base = os.path.commonpath([os.path.dirname(f) for f in files]) if files else ""
    used = set()
    for i, f in enumerate(files):
        name = os.path.basename(f)
        if progress: progress(i, len(files), f"Convirtiendo {name} ({i + 1} de {len(files)})")
        d = format_note(f, True, channel); d["original"] = os.path.normpath(f)
        try:
            rel = os.path.relpath(os.path.dirname(f), base) if base else "."
            stem = os.path.join(out_dir, rel, os.path.splitext(name)[0]); dst = stem + ".flac"; k = 2
            while os.path.normcase(os.path.abspath(dst)) in used: dst = f"{stem}_{k}.flac"; k += 1
            if os.path.abspath(dst) == os.path.abspath(f): raise ValueError("el archivo convertido reemplazaría al original; escoja otra carpeta")
            x = _read(f, None, True, channel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            sf.write(dst, np.clip(x, -1, 1), SR, subtype="PCM_16"); d["convertido"] = os.path.normpath(dst)
            used.add(os.path.normcase(os.path.abspath(dst)))
        except Exception as e:
            d["convertido"] = ""; d["ajuste"] = f"ERROR: {e}"
        rows.append(d)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out_dir, "conversion.csv"), index=False)
    if progress: progress(len(files), len(files), "Listo")
    return t


HOMOG_DIR = "convertidas_250kHz"   # subfolder (next to the originals) where homogenize() writes 250-kHz mono copies


def _homog_target(path):
    """where homogenize() puts the 250-kHz copy of a recording: <its folder>/convertidas_250kHz/<name>.flac
    (<name>_<ext>.flac if another audio file in that folder has the same name)"""
    d, name = os.path.split(os.path.abspath(path)); stem, ext = os.path.splitext(name)
    twins = [f for f in os.listdir(d) if f.lower().endswith(AUDIO_EXT) and os.path.splitext(f)[0] == stem and f != name]
    return os.path.join(d, HOMOG_DIR, (f"{stem}_{ext.lstrip('.').lower()}" if twins else stem) + ".flac")


def _homog_log(folder):
    p = os.path.join(folder, "conversion.csv")
    try:
        return pd.read_csv(p, dtype=str) if os.path.exists(p) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def check_files(files, channel=1):
    """review the format of the recordings before analysis. Only the sampling rate must be 250 kHz; recordings with
    several channels are analyzed with one channel (channel, the first by default) and need no conversion.
    One row per recording with: estado = "listo" (250 kHz), "convertido" (a valid 250-kHz copy from an earlier homogenize() exists; analizar = that copy),
    "convertir" (needs homogenize()) or "no_se_puede" (motivo says why); analizar = file to analyze (empty if none yet)."""
    rows = []
    for f in files:
        f = os.path.abspath(f); r = {"original": os.path.normpath(f), "frecuencia_Hz": None, "canales": None, "estado": "", "analizar": "", "motivo": ""}
        try:
            i = sf.info(f); r["frecuencia_Hz"], r["canales"] = i.samplerate, i.channels
        except Exception as e:
            r["estado"], r["motivo"] = "no_se_puede", f"no se puede leer ({e})"; rows.append(r); continue
        if i.channels > 1 and channel != "mean" and int(channel) > i.channels:
            r["estado"], r["motivo"] = "no_se_puede", f"no tiene el canal {channel} (tiene {i.channels})"
        elif i.samplerate == SR:
            r["estado"], r["analizar"] = "listo", r["original"]
            if i.channels > 1: r["motivo"] = f"{i.channels} canales: se analiza el canal {channel}"
        elif i.samplerate < MIN_SR:
            r["estado"], r["motivo"] = "no_se_puede", f"{i.samplerate} Hz es muy baja (mínimo {MIN_SR} Hz)"
        else:
            dst = _homog_target(f); log = _homog_log(os.path.dirname(dst)); ok = False
            if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(f) and len(log) and "original" in log:
                m = log[(log.original == r["original"]) & (log.convertido == os.path.normpath(dst))]
                ok = len(m) > 0 and (i.channels == 1 or str(m.iloc[-1].get("canal_usado", "")) == str(channel))
            r["estado"], r["analizar"] = ("convertido", os.path.normpath(dst)) if ok else ("convertir", "")
            r["motivo"] = f"{i.samplerate} Hz"
        rows.append(r)
    return pd.DataFrame(rows)


def homogenize(files, channel=1, progress=None):
    """convert the recordings that are not at 250 kHz into 250-kHz mono 16-bit FLAC copies (channel `channel`, the first
    by default) in a subfolder "convertidas_250kHz" next to each original (originals are never modified; recordings
    already at 250 kHz, with any number of channels, are left as they are). Each subfolder gets a conversion.csv. Returns check_files() after converting: column analizar
    has the file to analyze for every recording that can be analyzed."""
    t = check_files(files, channel); todo = t[t.estado == "convertir"]
    for k, (_, r) in enumerate(todo.iterrows()):
        f = r.original; name = os.path.basename(f); dst = _homog_target(f)
        if progress: progress(k, len(todo), f"Convirtiendo {name} a 250 kHz ({k + 1} de {len(todo)})")
        d = format_note(f, True, channel); d["original"] = os.path.normpath(f); d["canal_usado"] = str(channel) if r.canales > 1 else ""
        try:
            x = _read(f, None, True, channel); os.makedirs(os.path.dirname(dst), exist_ok=True)
            sf.write(dst, np.clip(x, -1, 1), SR, subtype="PCM_16"); d["convertido"] = os.path.normpath(dst)
        except Exception as e:
            d["convertido"] = ""; d["ajuste"] = f"ERROR: {e}"
        log = _homog_log(os.path.dirname(dst)); new = pd.DataFrame([d])
        if len(log) and "original" in log: log = log[log.original != d["original"]]
        pd.concat([log, new.astype(str)], ignore_index=True).to_csv(os.path.join(os.path.dirname(dst), "conversion.csv"), index=False)
    if progress: progress(len(todo), max(len(todo), 1), "Listo")
    return check_files(files, channel)


WARN_22_BEDDING = ("PRECAUCIÓN: el desempeño del contador de VUS de 22 kHz en grabaciones con burucha es pobre. Solo se validó "
                   "en grabaciones sin burucha (F1 = 0.85); con burucha encontró muy pocas de las llamadas anotadas (F1 = 0.27), "
                   "así que estos conteos de 22 kHz no son confiables: revise las detecciones en Raven antes de usarlas.")


def raven_table(c, classify=True, call_type="50"):
    lo, hi = CALL_BAND_HZ[str(call_type)]
    d = {"Selection": np.arange(1, len(c) + 1), "View": "Spectrogram 1", "Channel": 1,
         "Begin Time (s)": c.start.round(5).values, "End Time (s)": c.end.round(5).values,
         "Low Freq (Hz)": lo, "High Freq (Hz)": hi}
    if classify: d.update({"subtype": c.subtype.map(LAB_ES).values, "sequence": c.sequence.values, "confidence": c.confidence.round(3).values})
    return pd.DataFrame(d)


def run(files, out_dir, model_dir, summary=True, combined=True, classify=True, n_models=None, device="auto", threads=None,
        max_seconds=None, progress=None, resample=False, channel=1, originals=None, call_type="50", bedding=None):
    """Analyze a list of recordings. Writes one Raven selection table per recording (<name>.Table.1.selections.txt,
    one row per USV call) and all_calls.csv (all recordings). If summary: with classify, subtype_counts.csv and
    subtype_proportions.csv (calls of each subtype per recording, total, minutes analyzed, calls per minute);
    without classify (detection only, light detector), call_counts.csv (calls, minutes analyzed, calls per minute).
    resample / channel: how recordings that are not 250-kHz mono are read (see _read); every recording that needed an
    adjustment is listed in ajustes_de_formato.csv.
    originals: optional list (same order as files) with the original recording of each file, when files are the 250-kHz
    copies made by homogenize(). All outputs then refer to the original (name and path; times are the same, resampling
    does not change them); the analyzed copy is listed in ajustes_de_formato.csv.
    Recordings with the same name in different folders get _2, _3... in their output names.
    call_type="22": count 22-kHz calls (light detector contador_22khz; detection only, classify is ignored). Outputs get
    the suffix _22kHz (<name>.22kHz.Table.1.selections.txt, all_calls_22kHz.csv, call_counts_22kHz.csv) so they do not
    overwrite the 50-kHz results. This counter was validated only on recordings without bedding: with bedding=True a
    warning is returned (out["warning"]) and written to ADVERTENCIA_22kHz.txt in out_dir.
    progress(i, n, message) is called before / after each recording. Returns a dict with the output paths."""
    call_type = str(call_type)
    if call_type not in CALL_MODELS: raise ValueError("call_type must be '50' or '22'")
    if call_type == "22": classify = False
    sfx = "_22kHz" if call_type == "22" else ""; tsfx = ".22kHz" if call_type == "22" else ""
    os.makedirs(out_dir, exist_ok=True); files = list(files)
    origs = [os.path.normpath(o) for o in originals] if originals is not None else [os.path.normpath(f) for f in files]
    if len(origs) != len(files): raise ValueError("originals must have the same length as files")
    onames, seen = [], {}
    for o in origs:                                        # output names: original file name, unique
        nm = os.path.basename(o); k = seen.get(nm.lower(), 0) + 1; seen[nm.lower()] = k
        onames.append(nm if k == 1 else f"{os.path.splitext(nm)[0]}_{k}{os.path.splitext(nm)[1]}")
    if progress: progress(0, len(files), "Cargando modelos...")
    det = Detector(model_dir, n_models, device, threads) if classify else CallDetector(model_dir, device, threads, call_type, bedding)
    rows, errors, nmap, mins, adj = [], [], {}, {}, []
    fmt = {"resample": resample, "channel": channel}
    cols = ["start", "end", "n_subunits", "sequence", "subtype", "confidence"] if classify else ["start", "end"]
    for i, f in enumerate(files):
        name = onames[i]; orig = origs[i]; t0 = time.time()
        if progress: progress(i, len(files), f"Analizando {name} ({i + 1} de {len(files)})")
        try:
            msg = f"Analizando {name} ({i + 1} de {len(files)})"
            det.sub = (lambda fr, i=i, msg=msg: progress(i + fr, len(files), msg)) if progress else None
            c, _ = det.process(f, max_seconds, fmt)
            if os.path.normcase(os.path.abspath(orig)) != os.path.normcase(os.path.abspath(f)):
                note = format_note(orig, True, channel); note["archivo"] = name; note["ruta_original"] = orig; note["copia_analizada"] = f
                note["ajuste"] = "se analizó la copia a 250 kHz (" + note["ajuste"] + ")"; adj.append(note)
            else:
                note = format_note(f, resample, channel); note["archivo"] = name
                if note["ajuste"] != "ninguno": adj.append(note)
            dur = sf.info(f).duration; mins[name] = min(dur, max_seconds) / 60 if max_seconds else dur / 60
        except Exception as e:
            errors.append({"archivo": name, "error": str(e)}); continue
        if c is None: c = pd.DataFrame(columns=cols)
        c = c.copy(); c[["start", "end"]] = c[["start", "end"]].astype(float)          # empty table: object dtype
        if "confidence" in c: c["confidence"] = c["confidence"].astype(float)
        c["duration_ms"] = ((c.end - c.start) * 1000).astype(float)
        base = os.path.splitext(name)[0]
        raven_table(c, classify, call_type).to_csv(os.path.join(out_dir, base + tsfx + ".Table.1.selections.txt"), sep="\t", index=False)
        rows.append(c.assign(archivo=name, ruta=orig)); nmap[name] = len(c)
        if progress: progress(i + 1, len(files), f"{name}: {len(c)} VUS ({time.time() - t0:.0f} s)")
    out = {"n_files": len(files), "n_ok": len(nmap), "errors": errors, "device": det.dev, "n_model_sets": det.n_sets, "classify": classify,
           "call_type": call_type}
    if call_type == "22" and bedding:
        out["warning"] = WARN_22_BEDDING
        with open(os.path.join(out_dir, "ADVERTENCIA_22kHz.txt"), "w", encoding="utf-8") as fh: fh.write(WARN_22_BEDDING + "\n")
    allc = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["archivo", "subtype"] + cols)
    if combined and len(allc):
        a = allc[["archivo"] + cols + ["duration_ms", "ruta"]].copy()
        if classify: a["subtype"] = a.subtype.map(LAB_ES)
        a.round(5).to_csv(os.path.join(out_dir, f"all_calls{sfx}.csv"), index=False); out["all_calls"] = os.path.join(out_dir, f"all_calls{sfx}.csv")
    if summary:
        names = [nm for nm in onames if nm in nmap]; rmap = dict(zip(onames, origs))
        ruta = pd.Series([rmap[nm] for nm in names], index=names)
        m = pd.Series(mins, dtype=float).reindex(names).round(3)
        if classify:
            cnt = pd.crosstab(allc.archivo, allc.subtype).reindex(index=names, columns=LAB, fill_value=0) if len(allc) else \
                pd.DataFrame(0, index=names, columns=LAB)
            cnt.columns = [LAB_ES[l] for l in LAB]; cnt.index.name = "archivo"; tot = cnt.sum(1)
            cnt.assign(total=tot, minutos=m, VUS_por_minuto=(tot / m).round(2), ruta=ruta).to_csv(os.path.join(out_dir, "subtype_counts.csv"))
            cnt.div(tot.replace(0, np.nan), axis=0).round(4).assign(total=tot).to_csv(os.path.join(out_dir, "subtype_proportions.csv"))
            out["counts"] = os.path.join(out_dir, "subtype_counts.csv"); out["proportions"] = os.path.join(out_dir, "subtype_proportions.csv")
        else:
            n = pd.Series(nmap, dtype=float).reindex(names)
            pd.DataFrame({"VUS": n.astype("Int64"), "minutos": m, "VUS_por_minuto": (n / m).round(2), "ruta": ruta}).rename_axis("archivo").to_csv(os.path.join(out_dir, f"call_counts{sfx}.csv"))
            out["counts"] = os.path.join(out_dir, f"call_counts{sfx}.csv")
    if errors: pd.DataFrame(errors).to_csv(os.path.join(out_dir, f"errors{sfx}.csv"), index=False)
    if adj: pd.DataFrame(adj).to_csv(os.path.join(out_dir, f"ajustes_de_formato{sfx}.csv"), index=False); out["format_adjustments"] = os.path.join(out_dir, f"ajustes_de_formato{sfx}.csv")
    out["n_adjusted"] = len(adj)
    if progress: progress(len(files), len(files), "Listo")
    return out


ANALYSES = {   # analysis -> list of (call_type, classify) stages
    "count50": [("50", False)], "count22": [("22", False)], "count50_22": [("50", False), ("22", False)],
    "classify50": [("50", True)], "classify50_count22": [("50", True), ("22", False)]}
_STAGE_WEIGHT = {False: 1.0, True: 8.0}            # relative run time of counting / classifying (for the progress bar)


def analyze(files, out_dir, model_dir, analysis="classify50", bedding=False, summary=True, n_models=None, device="auto",
            threads=None, max_seconds=None, progress=None, originals=None, channel=1):
    """Run one of the program's analyses (see ANALYSES): count 50-kHz calls, count 22-kHz calls, count both, classify
    50-kHz calls into subtypes, or classify 50-kHz calls and count 22-kHz calls. Each stage is a call to run(); all
    outputs go to out_dir (22-kHz outputs carry the suffix 22kHz). When both call types are analyzed and summary=True,
    resumen_50_y_22kHz.csv gives per recording the 50- and 22-kHz calls, minutes analyzed and calls per minute.
    bedding: whether the recordings have bedding; with a 22-kHz stage and bedding=True, out["warning"] holds the
    warning that the 22-kHz counter performs poorly with bedding (also written to ADVERTENCIA_22kHz.txt).
    Returns a dict: stages (the run() result of each stage), n_files, n_ok, errors, device, warning, counts."""
    if analysis not in ANALYSES: raise ValueError(f"analysis must be one of {list(ANALYSES)}")
    stages = ANALYSES[analysis]; w = [_STAGE_WEIGHT[c] for _, c in stages]; tot = sum(w)
    res, done = [], 0.0
    for k, (ct, cl) in enumerate(stages):
        lab = ("Clasificando VUS de 50 kHz" if cl else f"Contando VUS de {ct} kHz") + (f" (paso {k + 1} de {len(stages)})" if len(stages) > 1 else "")
        def prog(i, n, msg, a=done / tot, b=w[k] / tot, lab=lab):
            if progress: progress(a + b * i / max(n, 1), 1, f"{lab}: {msg}")
        res.append(run(files, out_dir, model_dir, summary=summary, classify=cl, n_models=n_models, device=device, threads=threads,
                       max_seconds=max_seconds, progress=prog, channel=channel, originals=originals, call_type=ct, bedding=bedding))
        done += w[k]
    out = {"analysis": analysis, "stages": res, "n_files": res[0]["n_files"], "n_ok": min(r["n_ok"] for r in res),
           "errors": [dict(e, analisis=f"{r['call_type']} kHz") for r in res for e in r["errors"]], "device": res[0]["device"],
           "warning": next((r["warning"] for r in res if r.get("warning")), None), "counts": res[0].get("counts")}
    if summary and len(stages) == 2 and all(r.get("counts") for r in res):
        a, b = (pd.read_csv(r["counts"]) for r in res)
        n50 = a["total"] if "total" in a else a["VUS"]
        s = pd.DataFrame({"archivo": a.archivo, "VUS_50kHz": n50}).merge(b[["archivo", "VUS", "minutos", "ruta"]].rename(columns={"VUS": "VUS_22kHz"}), on="archivo", how="left")
        s["VUS_50kHz_por_minuto"] = (s.VUS_50kHz / s.minutos).round(2); s["VUS_22kHz_por_minuto"] = (s.VUS_22kHz / s.minutos).round(2)
        p = os.path.join(out_dir, "resumen_50_y_22kHz.csv")
        s[["archivo", "VUS_50kHz", "VUS_22kHz", "minutos", "VUS_50kHz_por_minuto", "VUS_22kHz_por_minuto", "ruta"]].to_csv(p, index=False)
        out["counts"] = p
    if progress: progress(1, 1, "Listo")
    return out
