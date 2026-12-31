"""Comparison of the four methods with a random order of pixels (Table A.8).

The deletion and the insertion test use the same blurred image. Deleting a set of pixels
therefore gives the same image as inserting all other pixels, and a random order of pixels
has the same expected area in both tests. The insertion area minus the deletion area is
zero on average for a random order and positive for a map that ranks the pixels better
than chance. No random map has to be run.

The difference is tested against zero with the Wilcoxon signed-rank test
(zero_method="zsplit") on the units of the main tests:
  LC25000 (seeds 42, 123, 7)     parent tile
  LungHist700 and Chaoyang       image, without retraining
  LungHist700 after fine tuning  patient
Holm correction is applied over the four methods.

Inputs: the same files in results/ that the other test scripts read.
Output: stats_output/random_order_tests.csv

Run: python random_order_tests.py
"""
import numpy as np
import pandas as pd

# The helpers below are the ones used for the other tables, so the tests are identical.
from stem_map_tests import paired_p, wide
from tile_level_tests import OUT, RES, SEEDS, holm, xai_images

METHODS = ["influence_cc", "grad_cam_last", "lime", "mamba_lrp"]    # the four methods of Table 4


def against_random(dataset, table, units):
    """Test insertion area minus deletion area against zero for each method of one dataset.

    table: one row per image and one column per (method, metric)
    units: the parent tile, image or patient of each row of the table
    """
    rows = []
    for method in METHODS:
        insertion = table[(method, "insertion_auc")]                # insertion area per image
        deletion = table[(method, "deletion_auc")]                  # deletion area per image
        difference = insertion - deletion                           # zero on average for a random order
        unit_means = difference.groupby(units).mean()               # one mean per tile, image or patient
        rows.append(dict(dataset=dataset, method=method, difference=difference.mean(),
                         p=paired_p(unit_means)))
    corrected = holm([row["p"] for row in rows])                    # Holm correction over the four methods
    for row, p_holm in zip(rows, corrected):
        row["p_holm"] = p_holm
        row["verdict"] = "not different from random"
        if p_holm < 0.05 and row["difference"] > 0:
            row["verdict"] = "better than random"
        if p_holm < 0.05 and row["difference"] < 0:
            row["verdict"] = "worse than random"
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rows = []

    # LC25000: Grad-CAM at the last Mamba layer is in the Grad-CAM run, the other methods in the original run
    for seed in SEEDS:
        original = pd.read_csv(RES / f"lc25000_seed{seed}" / "per_image_metrics.csv")
        gradcam = pd.read_csv(RES / f"gradcam_seed{seed}" / "per_image_metrics.csv")
        frame = pd.concat([original[original.method.isin(METHODS)],
                           gradcam[gradcam.method == "grad_cam_last"]])
        tiles = xai_images(seed).group_ref.to_numpy()               # parent tile of each of the 200 images
        rows += against_random(f"LC25000 seed {seed}", wide(frame), tiles)

    # external images without retraining: every method is in one file and each image is a unit
    external = pd.read_csv(RES / "gradcam_external" / "per_image_external_xai.csv")
    for dataset in ["LungHist700", "Chaoyang"]:
        table = wide(external[external.dataset == dataset])
        rows += against_random(dataset, table, np.arange(len(table)))

    # LungHist700 after fine tuning: the patient of each image comes from the prediction file
    original = pd.read_csv(RES / "lunghist700" / "per_image_xai_metrics.csv")
    gradcam = pd.read_csv(RES / "gradcam_lunghist700" / "per_image_xai_metrics.csv")
    predictions = pd.read_csv(RES / "lunghist700" / "oof_predictions.csv")
    frame = pd.concat([original[original.method.isin(METHODS)],
                       gradcam[gradcam.method == "grad_cam_last"]])
    table = wide(frame)
    patients = predictions.patient_id.to_numpy()[table.index]
    rows += against_random("LungHist700 fine tuned", table, patients)

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "random_order_tests.csv", index=False)
    print(result.round(4).to_string(index=False))
    print("saved", OUT / "random_order_tests.csv")


if __name__ == "__main__":
    main()
