"""Per-recording subtype count congruence: true (all manual calls) vs predicted (all detected calls)."""
import numpy as np, pandas as pd

def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2: return np.nan
    sxy = np.cov(x, y, bias=True)[0, 1]
    return 2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)

def congruence(gt, pred, labels, files, gt_col="subtype", pred_col="pred"):
    """gt / pred: one row per call with sound.files and subtype columns. Returns (per_subtype, per_recording, overall, tables)."""
    T = pd.crosstab(gt["sound.files"], gt[gt_col]).reindex(index=files, columns=labels, fill_value=0)
    Pc = pd.crosstab(pred["sound.files"], pred[pred_col]).reindex(index=files, columns=labels, fill_value=0)
    T, Pc = T.fillna(0), Pc.fillna(0)
    keep = T.sum(1) > 0
    Tp, Pp = T[keep].div(T[keep].sum(1), axis=0), Pc[keep].div(Pc[keep].sum(1).replace(0, np.nan), axis=0).fillna(0)
    rows = []
    for l in labels:
        rows.append({"subtype": l, "true_total": int(T[l].sum()), "pred_total": int(Pc[l].sum()),
                     "count_r": np.corrcoef(T[l], Pc[l])[0, 1] if T[l].std() > 0 and Pc[l].std() > 0 else np.nan,
                     "count_ccc": ccc(T[l], Pc[l]),
                     "prop_r": np.corrcoef(Tp[l], Pp[l])[0, 1] if Tp[l].std() > 0 and Pp[l].std() > 0 else np.nan,
                     "prop_ccc": ccc(Tp[l], Pp[l]),
                     "prop_true_pooled": T[l].sum() / T.values.sum(), "prop_pred_pooled": Pc[l].sum() / Pc.values.sum()})
    per_sub = pd.DataFrame(rows)
    per_rec = pd.DataFrame({"n_true": T[keep].sum(1), "n_pred": Pc[keep].sum(1),
                            "prop_overlap": np.minimum(Tp, Pp).sum(1),            # 1 - Bray-Curtis on proportions
                            "prop_r": [np.corrcoef(a, b)[0, 1] for a, b in zip(Tp.values, Pp.values)],
                            "prop_ccc": [ccc(a, b) for a, b in zip(Tp.values, Pp.values)]})
    overall = {"total_count_r": np.corrcoef(T.sum(1), Pc.sum(1))[0, 1], "total_count_ccc": ccc(T.sum(1), Pc.sum(1)),
               "cell_count_ccc": ccc(T.values.ravel(), Pc.values.ravel()),         # recording x subtype counts
               "cell_prop_ccc": ccc(Tp.values.ravel(), Pp.values.ravel()),
               "mean_prop_overlap": per_rec.prop_overlap.mean(), "median_prop_overlap": per_rec.prop_overlap.median(),
               "mean_prop_ccc_within_recording": per_rec.prop_ccc.mean(),
               "pooled_prop_overlap": np.minimum(T.sum() / T.values.sum(), Pc.sum() / Pc.values.sum()).sum()}
    return per_sub, per_rec, overall, (T, Pc)
