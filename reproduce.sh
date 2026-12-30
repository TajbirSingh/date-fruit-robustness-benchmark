#!/usr/bin/env bash
# Re-runs every experiment reported in the paper on the released folds (seed 0).
# Usage: bash reproduce.sh /path/to/date_fruits   (folder with one sub-folder per cultivar)
# Each run takes roughly 1-2 h on a single T4 / RTX 4060 GPU. Finished folds are skipped (--resume).
set -e
DATA=${1:?usage: reproduce.sh <dataset_root>}
C="--data $DATA --splits splits/splits.json --seeds 0 --robust --resume --cache-dir cache"
CNX=convnext_tiny.fb_in22k_ft_in1k
run() { out=$1; shift; python train.py $C --out runs/$out "$@"; }

# Baselines (Table 6, Table 7, Fig. 6)
run kg_convnext_plain       --arch timm:$CNX
run kg_convnext_gem         --arch timm:$CNX+gem
run kg_efficientnet_b0      --arch timm:efficientnet_b0
run kg_mobilenetv2          --arch timm:mobilenetv2_100
run vgg19_adam              --arch timm:vgg19_bn --opt adam --lr 1e-4
run paper_densenet_se_nadam --arch timm:densenet121+se --opt nadam --lr 2e-3
# Training-recipe sensitivity (Table 9): same models with the common AdamW recipe
run kg_vgg19_common         --arch timm:vgg19_bn
run kg_densenet_se_common   --arch timm:densenet121+se
# Exploratory MCF-Net ablation (Table 8)
run mcfnet                  --arch mcfnet
run abl_no_shape            --arch mcfnet --cues global,texture,color
run abl_no_color            --arch mcfnet --cues global,texture,shape
run v2_no_texture           --arch mcfnet --cues global,color
run v2_no_mask              --arch mcfnet --cues global,texture,color --no-mask
run v3_global_texture       --arch mcfnet --cues global,texture --no-mask
run v3_global_only          --arch mcfnet --cues global --no-mask
# Cross-machine check (Section 4.8): ConvNeXt-T trained a second time on another GPU
run convnext_tiny_plain     --arch timm:$CNX
