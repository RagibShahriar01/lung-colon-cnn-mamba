"""Paired tests on the external datasets without retraining (Table A.5 asterisks).

The explanation tests used 60 LungHist700 and 40 Chaoyang images, each treated
as independent. For every metric the influence map is compared with Grad-CAM at
the last Mamba layer, LIME and MambaLRP with the Wilcoxon signed-rank test on
images (zero_method="zsplit"), and Holm correction is applied over these three
comparisons.

Note: in the deletion and insertion tests the probability of the predicted class
is taken from the softmax over all five LC25000 classes, as stated in the paper.

Input (folder results/ next to this file):
  results/gradcam_external/per_image_external_xai.csv   from gradcam_notebooks/gradcam_external.ipynb
Output: stats_output/external_tests.csv

Run: python external_tests.py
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
    per = pd.read_csv(RES / "gradcam_external" / "per_image_external_xai.csv")
    rows = []
    for ds in ["LungHist700", "Chaoyang"]:
        for metric in METRICS:
            q = per[(per.dataset == ds) & (per.metric == metric)]
            ref = q[q.method == "influence_cc"].set_index("image").value
            R = []
            for other in BASELINES:
                A, B = ref.align(q[q.method == other].set_index("image").value, join="inner")
                try:
                    p = wilcoxon(A, B, zero_method="zsplit").pvalue
                except ValueError:
                    p = 1.0
                R.append(dict(dataset=ds, metric=metric, other=other, ref=A.mean(), oth=B.mean(),
                              diff=(A - B).mean(), p=p, n=len(A)))
            for r, a in zip(R, holm([r["p"] for r in R])):
                r["p_holm"] = a
            rows += R
    res = pd.DataFrame(rows)
    res["verdict"] = res.apply(verdict, axis=1)
    res.to_csv(OUT / "external_tests.csv", index=False)
    print("saved", OUT / "external_tests.csv")


if __name__ == "__main__":
    main()
