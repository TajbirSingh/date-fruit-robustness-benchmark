# Date-fruit cultivar recognition: clean accuracy is saturated, robustness is not

Code, fold assignments and out-of-fold predictions for the paper

> Tajbir Singh and Satinder Kaur. *Clean accuracy is saturated, robustness is not: a re-evaluation of deep learning models
> for date-fruit cultivar recognition.* Manuscript under review.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25251739

The study re-evaluates CNN architectures on the public **Date Fruit Image Dataset in Controlled Environment**
(1,658 images, 9 cultivars) under one controlled protocol: duplicate-grouped, stratified 5-fold
cross-validation; a fixed training budget; cross-validation-aware corrected t-tests with Holm adjustment;
calibration error; and 7 synthetic corruptions at 3 severities.

## What is in this repository

| Path | Contents |
|---|---|
| `splits/splits.json` | The fold assignment used for every model (stratified group 5-fold, seed 0), keyed by cultivar folder and file name, with the near-duplicate group. Use it to compare new models on identical test images. |
| `results/<run>/oof_s0_f<k>.npz` | Out-of-fold class probabilities for every image (`prob`), true label (`y`) and image index (`ids`), one file per fold. |
| `results/<run>/results.json` | Per-fold metrics: accuracy, macro-P/R/F1, Cohen's κ, ECE and accuracy under each of the 21 corruption conditions. |
| `results/<run>/summary.json` | Means over folds. |
| `paper_stats.py` | Reproduces the statistics in Tables 6, 8, 9 and A1 from `results/`. No GPU needed. |
| `make_figures.py` | Redraws Figs. 1, 3, 4, 6 and 7 from `results/`. |
| `train.py`, `mcfnet/` | Training and evaluation code (all models, the corruption suite, the MCF-Net variants). |
| `reproduce.sh`, `reproduce.ps1` | Re-run every experiment in the paper on the released folds. |
| `export_splits.py` | Recreates `splits.json` from the dataset and checks it against a finished run. |
| `eval_external.py` | Tests the saved fold models of a run (`--save-weights`) on any external photo set listed in a manifest CSV (path, label, source). |
| `kaggle_external.py` | Kaggle runner that retrains the paper's models on the released folds, saves the fold models and tests them on an external photo set. |

The dataset itself is not redistributed here. Download it from Kaggle (*Date Fruit Image Dataset in
Controlled Environment*, Alhamdan and Howe) and keep its layout: one folder per cultivar.

## Runs and the names used in the paper

| Run folder | Model in the paper |
|---|---|
| `kg_convnext_plain` | ConvNeXt-T (ImageNet-22k, fine-tuned on 1k) |
| `kg_convnext_gem` | ConvNeXt-T + GeM |
| `kg_efficientnet_b0` | EfficientNet-B0 |
| `kg_mobilenetv2` | MobileNetV2 |
| `vgg19_adam` | VGG19-BN (reference recipe: Adam, lr 1e-4) |
| `paper_densenet_se_nadam` | DenseNet121+SE (reference recipe: Nadam, lr 2e-3) |
| `kg_vgg19_common`, `kg_densenet_se_common` | The two reference models with the common AdamW recipe (Table 9) |
| `mcfnet` | MCF-Net, full (round-1 reference) |
| `abl_no_shape` | MCF-Net without shape (v2, round-2 reference) |
| `abl_no_color` | MCF-Net without colour |
| `v2_no_texture`, `v2_no_mask` | v2 without texture / without the foreground mask |
| `v3_global_texture`, `v3_global_only` | MCF-Net global + texture / global only |
| `convnext_tiny_plain` | ConvNeXt-T trained a second time on another GPU (cross-machine check, Section 4.8) |

All runs use fold seed 0. `vgg19_adam`, `paper_densenet_se_nadam`, `mcfnet` and `convnext_tiny_plain`
were trained on an NVIDIA RTX 4060 laptop GPU; all other runs on NVIDIA T4 GPUs (Kaggle).

## Quick start

```bash
python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate
pip install -r requirements.txt     # install the CUDA build of torch from pytorch.org if you have a GPU

python paper_stats.py               # statistics of Tables 6, 8, 9 and A1 (seconds, CPU only)
python make_figures.py              # figures into ./figures
```

To retrain everything (about 1-2 h per run on one T4 or RTX 4060):

```bash
bash reproduce.sh /path/to/date_fruits            # Linux / Kaggle
.\reproduce.ps1 C:\datasets\date_fruits           # Windows PowerShell
```

Results go to `runs/`. Training is not bit-for-bit deterministic across GPUs; on the same folds, two
ConvNeXt-T runs on different machines differed on 3 of 1,658 images (Section 4.8 of the paper).

## Comparing a new model with the paper

1. Train on `splits/splits.json` (`--splits splits/splits.json --seeds 0`) without any model selection
   on the test folds.
2. Compare per-fold accuracy and robustness with the corrected resampled t-test in `paper_stats.py`,
   not with a McNemar test on pooled out-of-fold predictions.
3. Report accuracy under the corruption suite (`--robust`) as well as clean accuracy.

Software used for the paper: Python 3.12, PyTorch 2.11.0 (CUDA 12.8), timm 1.0.31 (laptop runs); Kaggle runs used the Kaggle GPU (T4) image, whose versions are recorded in each run's log.

## Licence

Code: MIT (see `LICENSE`). Fold assignments and predictions (`splits/`, `results/`): CC BY 4.0.
The images belong to the dataset's authors and are subject to its own licence on Kaggle.

## Citation

See `CITATION.cff`. Please cite the paper and the dataset (Alhamdan and Howe, 2021).

## Independent external test (SODA photographs)

`external/` holds the independent test of Section 4.9 / 5.5 of the paper:

| Path | Contents |
|---|---|
| `external/manifest_external.csv` | The 242 SODA photographs used (single whole fruits of 7 shared cultivars): SODA path, label used here, subset (primary = identical cultivar names), fruit group for the cluster bootstrap, and the fruit-centred crop box. |
| `external/results/<run>/ext_s0_f*.npz` | Class probabilities of each of the 5 fold models on the full photographs (8 models). |
| `external/results/<run>/crop_s0_f*.npz` | The same for the fruit-centred crops (ConvNeXt-T and the two reference configurations). |
| `external/external_stats.py` | Reproduces Table 10, the rank correlations, the paired differences and Fig. 8. |
| `external/scripts/` | Fruit segmentation (rembg / U²-Net) and the crop to the training scale. |

The photographs themselves are not redistributed here: download SODA (Bati & Kurdi, 2026, CC BY 4.0,
https://huggingface.co/datasets/gfbati/soda) and use `original_path` in the manifest. To test saved fold models on
another photo set, train with `--save-weights` and run `eval_external.py` with a manifest (`path,label,source`).

```bash
python external/external_stats.py
```
