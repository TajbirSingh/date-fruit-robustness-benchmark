#!/usr/bin/env bash
# Full experiment suite for the paper. One GPU (T4/P100/A100). Approximate total time on a T4:
# ~1 h per 5-fold x 3-seed run of MCF-Net at 384 px; baselines are faster.
#   bash run_experiments.sh /kaggle/input/date-fruit-image-dataset-in-controlled-environment
set -e
DATA=${1:?usage: run_experiments.sh <dataset_root>}
C="--data $DATA --cache-dir cache --robust"

# ---- 1. Proposed model -------------------------------------------------------------------
python train.py $C --arch mcfnet --out runs/mcfnet

# ---- 2. Baselines under the SAME protocol --------------------------------------------------
# Paper's method (DenseNet121 + SE attention, Nadam, lr 2e-3 as in their Table 2)
python train.py $C --arch timm:densenet121+se --opt nadam --lr 2e-3 --out runs/paper_densenet_se_nadam
# Paper's best reported model (VGG19 + Adam)
python train.py $C --arch timm:vgg19_bn --opt adam --lr 1e-4 --out runs/vgg19_adam
# Other paper baselines
python train.py $C --arch timm:efficientnet_b0 --out runs/efficientnet_b0
python train.py $C --arch timm:mobilenetv2_100 --out runs/mobilenetv2
python train.py $C --arch timm:hrnet_w18 --out runs/hrnet_w18
python train.py $C --arch timm:inception_v3 --img 299 --out runs/inception_v3
# Strong modern baselines (prove the gain is not just a better backbone)
python train.py $C --arch timm:convnext_tiny.fb_in22k_ft_in1k --out runs/convnext_tiny_plain
python train.py $C --arch timm:convnext_tiny.fb_in22k_ft_in1k+se --out runs/convnext_tiny_se
python train.py $C --arch timm:vit_small_patch16_384.augreg_in21k_ft_in1k --out runs/vit_small

# ---- 3. Ablations --------------------------------------------------------------------------
python train.py $C --arch mcfnet --cues global,color,shape        --out runs/abl_no_texture
python train.py $C --arch mcfnet --cues global,texture,shape      --out runs/abl_no_color
python train.py $C --arch mcfnet --cues global,texture,color      --out runs/abl_no_shape
python train.py $C --arch mcfnet --cues global                    --out runs/abl_global_only
python train.py $C --arch mcfnet --no-mask                        --out runs/abl_no_mask
python train.py $C --arch mcfnet --cue-drop 0                     --out runs/abl_no_cuedrop
python train.py $C --arch mcfnet --w-aux 0                        --out runs/abl_no_aux
python train.py $C --arch mcfnet --opt nadam                      --out runs/abl_nadam

# ---- 4. Paper-comparable single 80/20 split (5 different seeds) ---------------------------
python train.py $C --arch mcfnet --split holdout --seeds 0,1,2,3,4 --out runs/mcfnet_holdout
python train.py $C --arch timm:vgg19_bn --opt adam --lr 1e-4 --split holdout --seeds 0,1,2,3,4 --out runs/vgg19_holdout

# ---- 5. Tables -----------------------------------------------------------------------------
python compare.py runs/mcfnet runs/paper_densenet_se_nadam runs/vgg19_adam runs/efficientnet_b0 \
  runs/mobilenetv2 runs/hrnet_w18 runs/inception_v3 runs/convnext_tiny_plain runs/convnext_tiny_se \
  runs/vit_small | tee table_main.md
python compare.py runs/mcfnet runs/abl_no_texture runs/abl_no_color runs/abl_no_shape \
  runs/abl_global_only runs/abl_no_mask runs/abl_no_cuedrop runs/abl_no_aux runs/abl_nadam | tee table_ablation.md
