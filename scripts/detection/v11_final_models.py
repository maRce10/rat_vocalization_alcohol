"""v11: final candidates, trained with ALL the training + validation recordings (the test recordings are not read here).
  classifier: v7 version full_soft_eff (whole band, EfficientNetV2-S, half of the target from models that did not see the call)
Usage: python v11_final_models.py -> ~/perch_work/v11/full_soft_eff.pt (weights), output/v11_final/training.csv"""
import os, sys
sys.argv = ["x"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from v7_overnight import *
W = os.path.expanduser("~/perch_work/v11"); O11 = os.path.join(P, "output/v11_final"); os.makedirs(W, exist_ok=True); os.makedirs(O11, exist_ok=True)
parts = ["full", "soft", "eff"]; s_ = 3000; t_ = time.time(); sess = C.session.values
sp = pd.read_csv(os.path.expanduser("~/Dropbox/Projects/rat_usv_training_data/data/processed/recordings.csv")).set_index("sound.files")["split"]
assert not (C.file.map(sp) == "test").any(), "test recordings in the training set"
tr = np.where((AUG.kind == "manual").values)[0]; us = np.array(sorted(set(sess[AUG.src.values[tr]])))
g_ = dict(zip(np.random.default_rng(s_).permutation(us), np.arange(len(us)) % 3)); gi = np.array([g_[x] for x in sess]); soft = np.zeros((len(C), len(LAB)), np.float32)
print(len(tr), "calls,", len(us), "sessions", flush=True)
for j in range(3):
    t = fit7(["full", "eff"], tr[gi[AUG.src.values[tr]] != j], s_ + 10 * (j + 1)); q = np.where(gi == j)[0]; soft[q] = pred7(t, ["full", "eff"], q, False)
    print(f"teacher {j}: accuracy on calls it did not see {np.mean(soft[q].argmax(1) == Y[q]):.4f} ({(time.time() - t_) / 60:.0f} min)", flush=True); del t; torch.cuda.empty_cache()
np.save(f"{W}/soft_targets.npy", soft); net = fit7(parts, tr, s_, soft)
torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "parts": parts, "classes": list(LAB)}, f"{W}/full_soft_eff.pt")
pd.DataFrame([{"model": "full_soft_eff", "calls": len(tr), "sessions": len(us), "recordings": C.file.nunique(), "minutes": round((time.time() - t_) / 60)}]).to_csv(f"{O11}/training.csv", index=False); print("saved", flush=True)
