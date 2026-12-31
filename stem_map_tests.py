"""Metrics and paired tests of the two stem maps (Table A.7).

The stem maps are Grad-CAM and HiResCAM on the tokens that enter the first Mamba
layer. In the metric files they are called grad_cam_stem and grad_cam. Each one is
compared with the influence map on the same images as in the main tests:
  LC25000 (seeds 42, 123, 7)     parent tile as the unit
  LungHist700 and Chaoyang       image as the unit, without retraining
  LungHist700 after fine tuning  patient as the unit
The test is the Wilcoxon signed-rank test (zero_method="zsplit"). Holm correction is
applied within each metric over the two stem maps.

Inputs: the same files in results/ that the other three test scripts read.
Output: stats_output/stem_map_tests.csv

Run: python stem_map_tests.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# The helpers below are the ones used for the main tables, so the tests are identical.
from tile_level_tests import HIGHER_IS_BETTER, METRICS, OUT, RES, SEEDS, holm, verdict, xai_images

STEM_MAPS = ["grad_cam_stem", "grad_cam"]                   # Grad-CAM and HiResCAM at the stem


def paired_p(unit_means):
    """P value of the Wilcoxon signed-rank test on one mean difference per unit."""
    try:
        return wilcoxon(unit_means, zero_method="zsplit").pvalue
    except ValueError:                                      # raised when every difference is zero
        return 1.0


def compare(dataset, table, units):
    """Compare both stem maps with the influence map for every metric of one dataset.

    table: one row per image and one column per (method, metric)
    units: the parent tile, image or patient of each row of the table
    """
    rows = []
    for metric in METRICS:
        pair = []
        for stem_map in STEM_MAPS:
            influence = table[("influence_cc", metric)]     # value of the influence map per image
            other = table[(stem_map, metric)]               # value of the stem map per image
            difference = influence - other                  # paired difference per image
            unit_means = difference.groupby(units).mean()   # one mean per tile, image or patient
            pair.append(dict(dataset=dataset, metric=metric, other=stem_map,
                             ref=influence.mean(), oth=other.mean(),
                             diff=difference.mean(), p=paired_p(unit_means)))
        corrected = holm([row["p"] for row in pair])        # Holm correction over the two stem maps
        for row, p_holm in zip(pair, corrected):
            row["p_holm"] = p_holm
        rows += pair
    return rows


def wide(frame):
    """Turn the long metric file into one row per image."""
    return frame.pivot(index="image", columns=["method", "metric"], values="value").sort_index()


def main():
    OUT.mkdir(exist_ok=True)
    rows = []

    # LC25000: the influence map is in the original run and the stem maps are in the Grad-CAM run
    for seed in SEEDS:
        original = pd.read_csv(RES / f"lc25000_seed{seed}" / "per_image_metrics.csv")
        gradcam = pd.read_csv(RES / f"gradcam_seed{seed}" / "per_image_metrics.csv")
        frame = pd.concat([original[original.method == "influence_cc"],
                           gradcam[gradcam.method.isin(STEM_MAPS)]])
        table = wide(frame)
        tiles = xai_images(seed).group_ref.to_numpy()       # parent tile of each of the 200 images
        rows += compare(f"LC25000 seed {seed}", table, tiles)

    # external images without retraining: every method is in one file and each image is a unit
    external = pd.read_csv(RES / "gradcam_external" / "per_image_external_xai.csv")
    for dataset in ["LungHist700", "Chaoyang"]:
        table = wide(external[external.dataset == dataset])
        rows += compare(dataset, table, np.arange(len(table)))

    # LungHist700 after fine tuning: the patient of each image comes from the prediction file
    original = pd.read_csv(RES / "lunghist700" / "per_image_xai_metrics.csv")
    gradcam = pd.read_csv(RES / "gradcam_lunghist700" / "per_image_xai_metrics.csv")
    predictions = pd.read_csv(RES / "lunghist700" / "oof_predictions.csv")
    frame = pd.concat([original[original.method == "influence_cc"],
                       gradcam[gradcam.method.isin(STEM_MAPS)]])
    table = wide(frame)
    patients = predictions.patient_id.to_numpy()[table.index]
    rows += compare("LungHist700 fine tuned", table, patients)

    result = pd.DataFrame(rows)
    result["verdict"] = result.apply(verdict, axis=1)       # better, same or worse for the influence map
    result.to_csv(OUT / "stem_map_tests.csv", index=False)
    print(result.round(4).to_string(index=False))
    print("saved", OUT / "stem_map_tests.csv")


if __name__ == "__main__":
    main()
