"""Summary of the curated training data set for the website (bedding sources pooled; no project names).
Output: website/data/dataset_summary.csv, dataset_split.csv, subtype_annotations.csv"""
import os, pandas as pd
TD = os.path.expanduser("~/Dropbox/Projects/rat_usv_training_data"); W = os.path.expanduser("~/Dropbox/Projects/rat_vocalization_alcohol/website/data")
r = pd.read_csv(os.path.join(TD, "data/processed/recordings.csv")); c = pd.read_csv(os.path.join(TD, "data/processed/calls.csv"))
r["condition"] = r.bedding.map({True: "Home cage with bedding", False: "Open field without bedding"})
r["split2"] = r.split.replace({"val": "train"})
S = r.groupby("condition").agg(recording_sets=("source", "nunique"), recordings=("sound.files", "size"), hours=("duration_s", lambda x: round(x.sum() / 3600, 1)),
                               calls_50khz=("n_calls", "sum"), calls_22khz=("n_calls_22khz", "sum")).reset_index()
S.to_csv(os.path.join(W, "dataset_summary.csv"), index=False)
P = r.groupby(["condition", "split2"]).agg(recordings=("sound.files", "size"), hours=("duration_s", lambda x: round(x.sum() / 3600, 1)),
                                           calls_50khz=("n_calls", "sum"), calls_22khz=("n_calls_22khz", "sum")).reset_index().rename(columns={"split2": "set"})
P.to_csv(os.path.join(W, "dataset_split.csv"), index=False)
st = c[c.subtype.notna()].groupby(["subtype", "split"]).size().unstack(fill_value=0); st["total"] = st.sum(1)
st.sort_values("total", ascending=False).reset_index().to_csv(os.path.join(W, "subtype_annotations.csv"), index=False)
c["dur_ms"] = (c.end - c.start) * 1000
print(S.to_string()); print(P.to_string()); print(st); print(c.merge(r[["sound.files", "condition"]]).groupby("condition").dur_ms.median())
