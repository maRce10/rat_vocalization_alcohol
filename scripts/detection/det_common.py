"""Shared settings for the USV detector: whole-recording spectrograms and coordinate conversions.

Spectrogram: 250 kHz, STFT 512 points (2 ms window), hop 256 (1.024 ms), 15-120 kHz (215 rows,
488 Hz each). dB minus the median of each frequency row in 60-s blocks (removes stationary noise),
clipped to 0-40 dB and stored as uint8, high frequencies on top.
Tiles for the detector: 640 frames (0.655 s), frequency axis resized to 320 px.
"""
import numpy as np, soundfile as sf, torch

AUDIO_DIR = "/home/m/perch_work/usv_data/c3188"  # local copy of Expansion: Projects/Ongoing/cin_alcohol_2024/audios_cin_alcohol_2023
P = "/home/m/Dropbox/Projects/rat_vocalization_alcohol"
SR, NFFT, HOP = 250000, 512, 256
HOP_S = HOP / SR
freqs = np.fft.rfftfreq(NFFT, 1 / SR)
FSEL = (freqs >= 15000) & (freqs <= 120000)
F_LO, F_HI, NF = freqs[FSEL][0], freqs[FSEL][-1], int(FSEL.sum())
TILE_W, TILE_H, STRIDE = 640, 320, 320
RY = TILE_H / NF  # rows -> pixels


def file_spectrogram(path, dev="cuda"):
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR, sr
    xt = torch.from_numpy(x).to(dev)
    S = torch.stft(xt, NFFT, HOP, window=torch.hann_window(NFFT, device=dev), center=False, return_complex=True)
    del xt
    S = S[torch.from_numpy(FSEL).to(dev)]
    db = 20 * torch.log10(S.abs() + 1e-10)
    del S
    block = int(round(60 / HOP_S))
    for b in range(0, db.shape[1], block):
        seg = db[:, b:b + block]
        seg -= seg.median(1, keepdim=True).values
    img = (db.clamp(0, 40) * (255 / 40)).to(torch.uint8).flip(0)
    return img.cpu().numpy()  # NF x T


def time_to_frame(t):
    return (np.asarray(t) * SR - NFFT / 2) / HOP


def frame_to_time(k):
    return (np.asarray(k) * HOP + NFFT / 2) / SR


def freq_to_row(f_khz):
    f = np.clip(np.asarray(f_khz) * 1000, F_LO, F_HI)
    return (F_HI - f) / (F_HI - F_LO) * (NF - 1)


def row_to_freq(r):
    return (F_HI - np.asarray(r) / (NF - 1) * (F_HI - F_LO)) / 1000


def file_spectrogram_long(path, dev="cuda"):
    """Same output as file_spectrogram, computed in 60-s blocks (for recordings too long for one GPU STFT)."""
    x, sr = sf.read(path, dtype="float32")
    assert sr == SR, sr
    T = (len(x) - NFFT) // HOP + 1; block = int(round(60 / HOP_S)); out = []
    win = torch.hann_window(NFFT, device=dev); fs = torch.from_numpy(FSEL).to(dev)
    for k0 in range(0, T, block):
        k1 = min(k0 + block, T)
        xt = torch.from_numpy(x[k0 * HOP:(k1 - 1) * HOP + NFFT]).to(dev)
        S = torch.stft(xt, NFFT, HOP, window=win, center=False, return_complex=True)[fs]
        db = 20 * torch.log10(S.abs() + 1e-10); db -= db.median(1, keepdim=True).values
        out.append((db.clamp(0, 40) * (255 / 40)).to(torch.uint8).flip(0).cpu().numpy())
    return np.concatenate(out, 1)  # NF x T
