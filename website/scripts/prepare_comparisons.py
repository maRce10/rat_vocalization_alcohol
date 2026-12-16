"""Collect the saved test results of every model round (output/*) into the tables of the model comparison page.
The site uses no project names: C3188 = "Bedding, set 1", bedding = "Bedding, set 2", no_bedding = "No bedding".
Output: website/data/*.csv (one table per section of the comparison page)"""
import os, pandas as pd
P = os.path.expanduser("~/Dropbox/Projects/rat_vocalization_alcohol"); O = os.path.join(P, "output"); W = os.path.join(P, "website/data")
rd = lambda f, **k: pd.read_csv(os.path.join(O, f), **k)
save = lambda d, n: (d.round(4).to_csv(os.path.join(W, n), index=False), print("\n" + n + "\n" + d.round(3).to_string()))
SETS = {"C3188 test": "Bedding, set 1", "bedding test": "Bedding, set 2", "no-bedding test": "No bedding"}

# 1. subtype of calls whose limits were drawn by people (calls split at random)
a = pd.concat([rd("perch/summary.csv"), rd("two_step/summary_two_step.csv"), rd("cnn_two_step/summary_cnn_two_step.csv")]).set_index("model")
pick = {"perch_factor8_logreg": "Bird-sound model (Perch) + logistic regression", "acoustic_features_random_forest": "Acoustic measurements + random forest",
        "two_step_rf_RF": "Two steps, pieces classified by random forest", "two_step_rf_CNN": "Two steps, pieces classified by image network"}
save(a.loc[list(pick)].rename(index=pick).rename_axis("approach").reset_index(), "manual_limits.csv")

# 2. whole recordings: find the calls, then give the subtype (18 test recordings of set 1)
c = rd("call_cnn_combo/summary_call_cnn_combo.csv").set_index("method"); f = rd("v3_final/test_summary.csv").set_index("method")
d = rd("detector_plus_cnn/summary_detector_plus_cnn.csv").set_index("subunit_classifier"); u = rd("v3_full/test_summary.csv").set_index("method")
s = rd("v3_full/test_fast_vs_accurate.csv").set_index("modo")
row = lambda n, r, acc, kap, dc: {"approach": n, "recall": r["recall"], "precision": r["precision"], "subtype_accuracy": r[acc], "kappa": r[kap], "found_and_correct": r[dc]}
A = ("subtype_acc_matched", "subtype_kappa_matched", "detected_and_correct_subtype"); B = ("subtype_acc", "kappa", "detected_and_correct"); C = ("subtipo_correcto", "kappa", "detectado_y_correcto")
save(pd.DataFrame([
    row("Piece detector alone", d.loc["detector"], *A), row("+ image network for the pieces", d.loc["average"], *A),
    row("+ image network for the whole call", c.loc["fusion w=0.7"], *A), row("Box detector (YOLO) for the pieces", f.loc["YOLO boxes -> rule (v2 detections)"], *B),
    row("Combination by gradient boosting, 4 copies", f.loc["stacked GBM (ens models)"], *B),
    row("4 copies, all training recordings", u.loc["full (4 train+val)"], *B),
    row("1 copy, all training recordings (in SqueakID)", s.loc["rápido: modelo 0"], *C)]), "find_classify.csv")

# 3. counters
def split(f):
    t = rd(f); t[["model", "set"]] = t.iloc[:, 0].str.split(" \\| ", expand=True, regex=True); t["set"] = t["set"].map(SETS); return t[["model", "set", "recall", "precision", "f1", "count_ccc"]]
o = split("v3_light/test_curated.csv"); o["model"] = o.model.str[0].map({"A": "Set 1 only", "B": "Set 1 + no bedding", "C": "Both bedding sets + no bedding"}); o["round"] = "training recordings"
F, N = split("v4_count/test_count50_full.csv"), split("v4_count/test_count50_band.csv"); K = "pair (as installed)"
v = pd.concat([N[N.model.str.contains("installed C")].assign(model="Trained with 22-kHz calls mixed in"), N[N.model.str.contains(K, regex=False)].assign(model="50-kHz calls only, 30–115 kHz band"),
               F[F.model.str.contains(K, regex=False)].assign(model="50-kHz calls only, whole spectrogram (in SqueakID)")]).assign(round="50 kHz")
F2, N2 = split("v4_count/test_count22_full.csv"), split("v4_count/test_count22_band.csv")
w = pd.concat([F2[F2.model.str.contains(K, regex=False)].assign(model="Whole spectrogram"), N2[N2.model.str.contains(K, regex=False)].assign(model="15–35 kHz band (in SqueakID)")]).assign(round="22 kHz")
save(pd.concat([o, v, w]), "counters.csv")

# 4. false-positive filters, F1 (last row: logistic regression without the bedding variable, rat_usv_training_data/README.md)
r = rd("v5_verifier/results_count50_full.csv"); r = r[r.set.isin(SETS)]; r["set"] = r.set.map(SETS)
r["model"] = r.model.map({"no filter": "No filter", "installed confidence filter": "Confidence threshold", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting", "logistic": "Logistic regression"})
x = pd.DataFrame({"model": "Logistic regression, bedding not used as a measurement", "set": list(SETS.values()), "f1": [0.913, 0.903, 0.816]})
save(pd.concat([r[["model", "set", "f1"]], x]), "filters.csv")

# 5. earlier tool (energy detector + random forest, 2021) on the same recordings
e = rd("compare_ohun/compare_ohun.csv"); e = e[e.model.isin(["new counter (installed)", "ohun (energy detector + random forest)"])]
e["model"] = e.model.map({"new counter (installed)": "Neural-network counter", "ohun (energy detector + random forest)": "Energy detector + random forest"})
e["set"] = e["set"].map({"no_bedding": "No bedding", "bedding": "Bedding, set 2"}); save(e[["call_type", "set", "model", "criterion", "annotated", "recall", "precision", "f1"]], "earlier_tool.csv")

# 6. whole-call counter against the detector of pieces: quality and speed
t = rd("v3_light/test_comparison.csv"); t.columns = ["model"] + list(t.columns[1:]); save(t[["model", "recall", "precision", "f1", "count_ccc", "cpu_s_per_15min_4threads"]], "speed.csv")

# 7. later attempts (v11: new detector and new call classifier, one-time test on the 18 annotated recordings of set 1; v12: settings tuned for counts)
t = rd("v11_final/test_summary.csv").merge(rd("v11_final/test_count_agreement.csv"), on="method")
t["model"] = t.method.map({"current": "SqueakID 0.8.0", "det_avg": "+ second detector, averaged", "cls_eff": "+ new call classifier", "candidate": "Both changes"})
save(t[["model", "recall", "precision", "f1", "subtype_acc_matched", "found_and_correct", "cell_abs_error", "mean_prop_overlap"]], "later_attempts.csv")
v = rd("v12_counts/summary.csv", index_col=0)["value"]
save(pd.DataFrame([{"settings": "SqueakID 0.8.0", "count_error": v["error_default"], "overlap": v["overlap_default"]},
                   {"settings": "Tuned for counts", "count_error": v["error_tuned"], "overlap": v["overlap_tuned"]}]), "count_tuning.csv")

# 8. stronger image networks for the subtype of each call (v13; 3 groups of sessions, 2 seeds)
save(rd("v13_backbones/summary.csv"), "networks.csv")

# 9. movement noise and one counter for all recordings (v14)
b = rd("v14_noise/bouts_summary.csv"); save(b[["group", "recordings", "impacts_per_s", "quiet_pct"]], "movement_noise.csv")
cv = rd("v14_counter/50_summary.csv"); cv = cv[cv.version.isin(["base", "gfilt"]) & (cv.group != "All")]
cv["version"] = cv.version.map({"base": "As in SqueakID 0.8.0", "gfilt": "With noise filter"})
save(cv[["version", "group", "recall", "precision", "f1", "count_error_pct"]], "noise_filter_cv.csv")
ts = rd("v14_final/test_summary.csv"); ts["counter"] = ts.counter.map({"SqueakID 0.8.0 (bedding option)": "SqueakID 0.8.0 (bedding option)",
                                                                      "gentle filter, no bedding option": "Noise filter, no bedding option"})
save(ts[["counter", "group", "recordings", "calls", "recall", "precision", "f1", "count_error_pct"]], "noise_filter_test.csv")
