"""Paired tests on LC25000 (Table 4 asterisks and Tables A.1 to A.3).

For each seed (42, 123, 7) the influence map is compared with Grad-CAM at the
last Mamba layer, LIME, MambaLRP and the three controls of Table A.4 on the same
200 test images. The 200 images come from about 120 parent tiles, so the parent
tile is the unit: per-image differences are averaged within each tile and the
tile means are tested with the Wilcoxon signed-rank test (zero_method="zsplit").
Holm correction is applied within each metric over the six comparisons. The 95%
interval is a cluster bootstrap over parent tiles (10,000 resamples).

Inputs (folder results/ next to this file):
  results/lc25000_seed{42,123,7}/image_index_with_groups.csv   from the seed runs
  results/lc25000_seed{42,123,7}/per_image_metrics.csv         from the seed runs
  results/gradcam_seed{42,123,7}/per_image_metrics.csv         from gradcam_notebooks/
Output: stats_output/lc25000_tile_tests.csv

Run: python tile_level_tests.py   (a few minutes because of the bootstrap)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "stats_output"

SEEDS = [42, 123, 7]
METRICS = ["iou_low", "iou_mid", "iou_high", "sanity_iou_full", "sanity_iou_mamba",
           "deletion_auc", "insertion_auc"]
HIGHER_IS_BETTER = {"iou_low": 1, "iou_mid": 1, "iou_high": 1, "sanity_iou_full": 0,
                    "sanity_iou_mamba": 0, "deletion_auc": 0, "insertion_auc": 1}
CONTROLS = ["influence_rollout", "influence_cc_last", "influence_cc_abs"]
BASELINES = ["grad_cam_last", "lime", "mamba_lrp"]
N_BOOT = 10000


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


def xai_images(seed):
    """Rebuild the grouped test split and the 200 explained images of one seed."""
    df = pd.read_csv(RES / f"lc25000_seed{seed}" / "image_index_with_groups.csv")
    _, b = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(df, df.y, groups=df.group_ref))
    tmp = df.iloc[b]
    _, t = next(GroupShuffleSplit(1, test_size=0.50, random_state=seed).split(tmp, tmp.y, groups=tmp.group_ref))
    te = tmp.iloc[t]
    rng = np.random.RandomState(seed); y = te.y.to_numpy(); sel = []
    for c in range(5):
        pos = np.flatnonzero(y == c)
        sel += rng.choice(pos, size=min(40, len(pos)), replace=False).tolist()
    return te.iloc[np.array(sorted(sel))].reset_index(drop=True)


def main():
    OUT.mkdir(exist_ok=True)
    rows_all = []
    for seed in SEEDS:
        xai = xai_images(seed)
        per = pd.concat([
            pd.read_csv(RES / f"lc25000_seed{seed}" / "per_image_metrics.csv"),
            pd.read_csv(RES / f"gradcam_seed{seed}" / "per_image_metrics.csv").query("method == 'grad_cam_last'"),
        ])
        # the metric files are in image order; check that the classes line up with the rebuilt sample
        assert (per.drop_duplicates("image").sort_values("image").cls.values == xai.cls.values).all(), seed
        grp = xai.group_ref.to_numpy(); tiles = np.unique(grp)
        gidx = [np.flatnonzero(grp == u) for u in tiles]
        W = {(m, me): g.sort_values("image").value.to_numpy() for (m, me), g in per.groupby(["method", "metric"])}
        print(f"seed {seed}: 200 images from {len(tiles)} parent tiles")
        for metric in METRICS:
            R = []
            for other in CONTROLS + BASELINES:
                A, B = W[("influence_cc", metric)], W[(other, metric)]
                d = A - B
                tile_means = np.array([d[ix].mean() for ix in gidx])
                try:
                    p = wilcoxon(tile_means, zero_method="zsplit").pvalue
                except ValueError:
                    p = 1.0
                rng = np.random.default_rng(seed); boot = np.empty(N_BOOT)
                for k in range(N_BOOT):
                    pick = rng.integers(0, len(gidx), len(gidx))
                    boot[k] = np.concatenate([d[gidx[j]] for j in pick]).mean()
                lo, hi = np.percentile(boot, [2.5, 97.5])
                R.append(dict(seed=seed, metric=metric, other=other, ref=A.mean(), oth=B.mean(),
                              diff=d.mean(), p=p, lo=lo, hi=hi))
            for r, a in zip(R, holm([r["p"] for r in R])):
                r["p_holm"] = a
            rows_all += R
    res = pd.DataFrame(rows_all)
    res["verdict"] = res.apply(verdict, axis=1)
    res.to_csv(OUT / "lc25000_tile_tests.csv", index=False)
    print("saved", OUT / "lc25000_tile_tests.csv")


if __name__ == "__main__":
    main()
