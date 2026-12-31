# Hybrid CNN and Mamba classifier for lung and colon histopathology

Code for the paper "Class-conditional state-space explanations for a hybrid CNN–Mamba classifier in lung and colon cancer histopathology: parent-tile-disjoint and external evaluation".

Authors: Hasibur Rahman, Ragib Shahriar, Md. Tazim Ahamed, Jahidur Rahman Apu, Tanvir Ahmed, Rifath Mahmud, Syeda Anika Tasnim (American International University-Bangladesh).

The model is a small convolutional stem followed by bidirectional Mamba layers. It is trained on LC25000 with a split where all images from the same original tile stay in the same set, so near copies of a test image never appear in training. The repository also has the code for our explanation map (the influence map), the baselines we compare it with, and the tests on two external datasets.

## Files

| File | What it does |
|---|---|
| `main_run_seed42.ipynb` | Main run (seed 42). Builds the grouped split, trains the model, and runs all explanation tests. Most tables and figures in the paper come from this notebook. |
| `seed7_run.ipynb` | Same code with seed 7. Used for the three-seed result. |
| `seed123_run.ipynb` | Same code with seed 123. Used for the three-seed result. |
| `ablation_mamba_only.ipynb` | Ablation. The convolutional stem is replaced by a direct patch embedding. Same split and seed as the main run. The last cell compares it with the earlier seed 42 run (97.65%). The paper compares it with the main run (98.06%). |
| `cnn_mamba_ARI_run.ipynb` | A second run with seed 42 (97.65%). It shows how much results change between runs with the same seed. |
| `resnet50_and_third_seed42_run.ipynb` | Trains the ResNet50 reference (98.61%) and trains the main model a third time with seed 42 (98.82%). Its external results belong to this third run. The paper reports those of the main run from `external_test.ipynb`. |
| `external_test.ipynb` | Loads the main run's weights and tests them on LungHist700 and Chaoyang with no extra training. Also tests the ResNet50 reference on the same data. |
| `lunghist700_finetune_cv.ipynb` | Fine-tunes the model on LungHist700 and runs the patient-level cross validation. |
| `gradcam_notebooks/` | Notebooks that add Grad-CAM at the last Mamba layer to the explanation tests on LC25000 (three seeds), the external data and LungHist700, and a notebook that saves the maps and curves behind Figs. 6 to 8. They also compute the two stem maps of Table A.7. See `gradcam_notebooks/HOW_TO_RUN.md`. |
| `tile_level_tests.py` | Paired tests on LC25000 for all three seeds, with the parent tile as the unit (Table 4 and Tables A.1 to A.3). |
| `external_tests.py` | Paired tests on the external datasets, with the image as the unit (Table A.5). |
| `patient_level_tests_lunghist700.py` | Paired tests on LungHist700 after fine tuning, with the patient as the unit (Table A.6). |
| `stem_map_tests.py` | Paired tests of Grad-CAM and HiResCAM at the stem on all datasets (Table A.7). |
| `random_order_tests.py` | Compares the four methods with a random order of pixels in the deletion and insertion tests (Table A.8). |
| `results/` | Per-image explanation metrics from the runs above, used by the five test scripts. |
| `lc25000_image_groups.csv` | Parent tile group of every LC25000 image. The split is built from this file. |

## Datasets

The datasets are not included here. Please download them from the official sources:

| Dataset | Download | Paper |
|---|---|---|
| LC25000 | https://github.com/tampapath/lung_colon_image_set | https://doi.org/10.48550/arXiv.1912.12142 |
| LungHist700 | https://doi.org/10.6084/m9.figshare.25459174 | https://doi.org/10.1038/s41597-024-03944-3 |
| Chaoyang | https://bupt-ai-cz.github.io/HSA-NRL/ (fill in the request form on this page) | https://doi.org/10.1109/TMI.2021.3125459 |

The parent tile groups in `lc25000_image_groups.csv` come from the LC25000-clean work of Batchkala et al. (https://github.com/GeorgeBatch/LC25000-clean, paper: https://doi.org/10.1007/978-3-031-73748-0_2).

## How to run

We ran all notebooks on Kaggle with a GPU. The notebooks look for their input files under `/kaggle/input`, so Kaggle is the easiest place to run them.

1. Create a new Kaggle notebook and upload the `.ipynb` file you want to run.
2. Add LC25000 as input. For the external notebooks, also add LungHist700 and Chaoyang.
3. Add `lc25000_image_groups.csv` as input.
4. For `external_test.ipynb`, also add the main run's weights (`weights_cnn_mamba_refgroup.pt`) and the ResNet50 weights (`weights_resnet50_lc25000_seed42.pt`, made by `resnet50_and_third_seed42_run.ipynb`). This notebook stops with an error if the weights are missing, and it checks that the loaded model gives 98.06% on the LC25000 test set.
5. Turn on the GPU and run all cells.

Each notebook has a `QUICK_TEST` switch at the top. Set it to `True` to check that everything works in a few minutes on a small subset. Set it to `False` for the full run. A full LC25000 run took about 4 hours on a T4, and so did the LungHist700 notebook.

The results are saved to `/kaggle/working`.

## Statistical tests

The per-image metrics used in the paper are in `results/`, so the tests can be repeated without the Kaggle runs:

```
python tile_level_tests.py
python external_tests.py
python patient_level_tests_lunghist700.py
python stem_map_tests.py
python random_order_tests.py
```

The output tables are written to `stats_output/`. The first three scripts compare the influence map with Grad-CAM at the last Mamba layer, LIME and MambaLRP, and on LC25000 and LungHist700 also with the three controls. The fourth compares it with Grad-CAM and HiResCAM at the stem. The fifth tests whether each method is better than a random order of pixels. They use the Wilcoxon signed-rank test with Holm correction within each metric. On LC25000 the parent tile is the unit and the 95% interval comes from a cluster bootstrap over parent tiles (10,000 resamples). On LungHist700 the patient is the unit. On the external datasets each image is treated as independent.

Packages used: PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn, scikit-image, Matplotlib and Pillow. All of them are already installed on Kaggle.

## Names in the paper and in the code

| Paper | Code |
|---|---|
| Influence map | `influence_cc` |
| Influence map without the prior | `influence_cc_last` |
| Influence map with absolute values | `influence_cc_abs` |
| Class-independent score | `influence_rollout` |
| Grad-CAM (at the last Mamba layer) | `grad_cam_last` |
| Grad-CAM at the stem | `grad_cam_stem` |
| HiResCAM at the stem | `grad_cam` |
| LIME | `lime` |
| MambaLRP | `mamba_lrp` |
| Ablation without convolutional stem | `mamba_only` |
| Hybrid CNN and Mamba network (main model) | `cnn_mamba` |

## Licence

MIT. See `LICENSE`.
