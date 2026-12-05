"""Paired tests on LungHist700 after fine tuning (Table A.6 asterisks).

The 107 explained test images come from 31 patients, so the patient is the
unit: per-image differences (influence map minus other method) are averaged
within each patient and the patient means are tested with the Wilcoxon
signed-rank test (zero_method="zsplit"). Holm correction is applied within each
metric over six comparisons: Grad-CAM at the last Mamba layer, LIME, MambaLRP
and the three controls.

Inputs (folder results/ next to this file):
  results/lunghist700/per_image_xai_metrics.csv          from lunghist700_finetune_cv.ipynb
  results/lunghist700/oof_predictions.csv                from lunghist700_finetune_cv.ipynb
  results/gradcam_lunghist700/per_image_xai_metrics.csv  from gradcam_notebooks/gradcam_lunghist700.ipynb
Output: stats_output/lunghist700_patient_tests.csv

Run: python patient_level_tests_lunghist700.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "stats_output"

METRICS = ["iou_low", "iou_mid", "iou_high", "sanity_iou_full", "sanity_iou_mamba",
           "deletion_auc", "insertion_auc"]
HIGHER_IS_BETTER = {"iou_low": 1, "iou_mid": 1, "iou_high": 1, "sanity_iou_full": 0,
                    "sanity_iou_mamba": 0, "deletion_auc": 0, "insertion_auc": 1}
CONTROLS = ["influence_rollout", "influence_cc_last", "influence_cc_abs"]
BASELINES = ["grad_cam_last", "lime", "mamba_lrp"]


def holm(p):
    p = np.asarray(p, float); n = len(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, (n - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def verdict(row):
    if row.p_holm >= 0.05:
        return "same"
    better = row["diff"] > 0 if HIGHER_IS_BETTER[row.metric] else row["diff"] < 0
    return "better" if better else "worse"


def main():
    OUT.mkdir(exist_ok=True)
    per = pd.concat([
        pd.read_csv(RES / "lunghist700" / "per_image_xai_metrics.csv"),
        pd.read_csv(RES / "gradcam_lunghist700" / "per_image_xai_metrics.csv").query("method == 'grad_cam_last'"),
    ])
    oof = pd.read_csv(RES / "lunghist700" / "oof_predictions.csv")
    imgs = np.sort(per.image.unique())
    grp = oof.patient_id.to_numpy()[imgs]          # "image" is the row index in oof_predictions.csv
    gidx = [np.flatnonzero(grp == u) for u in np.unique(grp)]
    print(f"{len(imgs)} images from {len(gidx)} patients")
    W = {(m, me): g.set_index("image").value.reindex(imgs).to_numpy() for (m, me), g in per.groupby(["method", "metric"])}
    rows = []
    for metric in METRICS:
        R = []
        for other in CONTROLS + BASELINES:
            d = W[("influence_cc", metric)] - W[(other, metric)]
            patient_means = np.array([d[ix].mean() for ix in gidx])
            try:
                p = wilcoxon(patient_means, zero_method="zsplit").pvalue
            except ValueError:
                p = 1.0
            R.append(dict(metric=metric, other=other, ref=W[("influence_cc", metric)].mean(),
                          oth=W[(other, metric)].mean(), diff=d.mean(), p=p))
        for r, a in zip(R, holm([r["p"] for r in R])):
            r["p_holm"] = a
        rows += R
    res = pd.DataFrame(rows)
    res["verdict"] = res.apply(verdict, axis=1)
    res.to_csv(OUT / "lunghist700_patient_tests.csv", index=False)
    print("saved", OUT / "lunghist700_patient_tests.csv")


if __name__ == "__main__":
    main()
