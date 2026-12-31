# Grad-CAM notebooks

These notebooks add Grad-CAM at the last Mamba layer to the explanation tests. They train nothing. Each one loads saved weights and first checks them against the earlier results. If a check fails, the notebook stops with a message, so a wrong input cannot give wrong numbers.

| Notebook | Part of the paper |
|---|---|
| `gradcam_lc25000_seed42.ipynb` | Table 4, Table A.1 |
| `gradcam_lc25000_seed123.ipynb` | Table A.2 |
| `gradcam_lc25000_seed7.ipynb` | Table A.3 |
| `gradcam_external.ipynb` | Table A.5 |
| `gradcam_lunghist700.ipynb` | Table A.6 |
| `figures_seed42.ipynb` | Saves the maps and curves behind Figs. 6 to 8 |

The first five notebooks also give the values of the two stem maps in Table A.7.

Each notebook computes three map types:

- `grad_cam_last`: Grad-CAM at the last Mamba layer. This is the Grad-CAM reported in the paper.
- `grad_cam_stem`: Grad-CAM at the convolutional stem. Reported in Table A.7.
- `grad_cam`: HiResCAM at the convolutional stem (gradient times feature without channel averaging). The original runs also computed it, so it checks that this run reproduces the earlier numbers. Reported in Table A.7.

## Step 1. Make one Kaggle dataset with the weight files

The weight files come from the original runs in this repository. Upload them into one Kaggle dataset with these folders:

| Folder | File | Made by |
|---|---|---|
| `seed42` | `weights_cnn_mamba_refgroup.pt` | `main_run_seed42.ipynb` |
| `seed123` | `weights_cnn_mamba_refgroup.pt` | `seed123_run.ipynb` |
| `seed7` | `weights_cnn_mamba_refgroup.pt` | `seed7_run.ipynb` |
| `resnet` | `weights_resnet50_lc25000_seed42.pt` | the ResNet50 reference trained on the same split. To train it again, set `REQUIRE_SAVED_RESNET = False` in `external_test.ipynb` |
| `lunghist` | `weights_cnn_mamba_lcpre_fold0.pt` to `fold4.pt` | `lunghist700_finetune_cv.ipynb` |

The three seed files have the same name. The notebook finds the right one by checking its test accuracy.

## Step 2. Run a notebook on Kaggle

1. Choose **Create > New Notebook > File > Import Notebook** and upload the `.ipynb` file.
2. Under **Add Input**, attach the weight dataset and LC25000. For `gradcam_external.ipynb` also attach LungHist700 and Chaoyang. For `gradcam_lunghist700.ipynb` also attach LungHist700.
3. Settings: **Accelerator GPU T4** and **Internet On**. Internet is used to download `lc25000_image_groups.csv` and LungHist700 when they are not attached.
4. Click **Save Version > Save & Run All (Commit)**.
5. Download the results zip from the **Output** tab.

## Step 3. Statistics

Put the per-image metric files from the outputs into `results/` as described in the main README, then run the five scripts in the repository root:

```
python tile_level_tests.py
python external_tests.py
python patient_level_tests_lunghist700.py
python stem_map_tests.py
python random_order_tests.py
```

The per-image files used for the paper are already in `results/`, so the scripts can be run without repeating the Kaggle runs.

## If a notebook stops with an error

The checks are meant to stop the run when an input is wrong. For example, "No attached weight file reproduces seed 42" means that the wrong weight files are attached.
