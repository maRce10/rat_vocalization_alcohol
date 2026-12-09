"""Shared definitions for the v3 improvement round (loads frame_detector_v2 + call_cnn_combo helpers).
Call load(sets) to compute spectrograms only for the recordings of the given sets."""
import os, sys, numpy as np, pandas as pd
from scipy.signal import stft
from scipy.ndimage import zoom
HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.expanduser("~/perch_work/v3")

def load(g, sets=("val", "test")):
    src = open(os.path.join(HERE, "frame_detector_v2.py")).read()
    cond = " or ".join(f'r.set == "{s}"' for s in sets) if sets else "False"
    src = src.replace("for _, r in split.iterrows():", "for _, r in split.iterrows():\n    if not (" + cond + "): continue")
    src = src.replace('tr_len = np.array([spec[f].shape[1] for f in files["train"]], float)', "tr_len = None")
    sys.argv = ["x", os.path.join(V3, "tmp")]
    import torch, torchvision, torch.nn as nn
    g.update({"stft": stft, "zoom": zoom, "torch": torch, "torchvision": torchvision, "nn": nn})
    exec(src[:src.index("# ---------------- training")], g)
    cc = open(os.path.join(HERE, "call_cnn_combo.py")).read()
    exec("dev = 'cuda'\n" + cc[cc.index("# ---------------- spectrogram windows"):cc.index("# ---------------- 1. call CNN")], g)
    exec(cc[cc.index("def decode_units(p):"):cc.index("def detected(fl):")], g)
