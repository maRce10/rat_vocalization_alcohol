"""Shared by the v14 scripts (denoising plan): curated training data and whole-recording spectrograms in pieces."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from det_common import *
import pandas as pd
CUR = "/home/m/Dropbox/Projects/rat_usv_training_data/data/processed"
DIRS = {"c3188": "/home/m/perch_work/usv_data/c3188", "bedding": "/home/m/perch_work/usv_data/bedding_all", "no_bedding": "/home/m/perch_work/old_usv/recs"}
GROUP = {"c3188": "Bedding, set 1", "bedding": "Bedding, set 2", "no_bedding": "No bedding"}

def spectrogram(path, minutes=10):
    """file_spectrogram in pieces of whole 60-s blocks (same result; long recordings do not fit in GPU memory)"""
    x, sr = sf.read(path, dtype="float32"); assert sr == SR, sr; x = x if x.ndim == 1 else x[:, 0]
    nfr = int(round(60 / HOP_S)) * minutes; out = []
    for a in range(0, (len(x) - NFFT) // HOP + 1, nfr):
        xt = torch.from_numpy(x[a * HOP:(a + nfr - 1) * HOP + NFFT]).to("cuda")
        S = torch.stft(xt, NFFT, HOP, window=torch.hann_window(NFFT, device="cuda"), center=False, return_complex=True)[torch.from_numpy(FSEL).to("cuda")]
        db = 20 * torch.log10(S.abs() + 1e-10); blk = int(round(60 / HOP_S))
        for b in range(0, db.shape[1], blk): seg = db[:, b:b + blk]; seg -= seg.median(1, keepdim=True).values
        out.append((db.clamp(0, 40) * (255 / 40)).to(torch.uint8).flip(0).cpu().numpy()); del S, db, xt
    return np.concatenate(out, 1)
