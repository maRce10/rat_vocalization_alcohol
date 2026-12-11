"""v11: detector with stronger augmentation (v8 version aug) trained with ALL the training recordings (validation recordings only to choose
the checkpoint, as in the current detector; the test recordings are not loaded). It is meant to be averaged with the current detector.
Usage: python v11_final_detector.py -> ~/perch_work/v11/detector_aug.pt"""
import os, sys
sys.argv = ["x"]; __file__ = os.path.abspath(__file__).replace("v11_final_detector.py", "v8_detector.py")
src_ = open(__file__).read(); exec(src_[:src_.index("rows = []")])
assert not set(tr_split.flac) & set(files.get("test", [])) and not set(tr_split.flac) & set(files["val"])
t0 = time.time(); net = train8("aug", tr_split.flac.tolist(), 310); os.makedirs(os.path.expanduser("~/perch_work/v11"), exist_ok=True)
torch.save(net.state_dict(), os.path.expanduser("~/perch_work/v11/detector_aug.pt")); print(f"detector saved ({(time.time() - t0) / 60:.0f} min, {len(tr_split)} recordings)", flush=True)
