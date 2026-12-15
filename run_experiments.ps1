# Windows PowerShell version of run_experiments.sh
#   .\run_experiments.ps1 -Data "D:\datasets\date_fruits" -Bs 24 -Img 384
param(
  [Parameter(Mandatory=$true)][string]$Data,
  [int]$Bs = 24,
  [int]$Img = 384,
  [int]$Workers = 4
)
$ErrorActionPreference = "Stop"
$C = @("--data", $Data, "--cache-dir", "cache", "--robust", "--bs", $Bs, "--img", $Img, "--workers", $Workers)

function Run($argsList) {
  Write-Host ">>> python train.py $argsList" -ForegroundColor Cyan
  python train.py @argsList
  if ($LASTEXITCODE -ne 0) { throw "train.py failed" }
}

# 1. Proposed model
Run ($C + @("--arch","mcfnet","--out","runs/mcfnet"))

# 2. Baselines (same protocol)
Run ($C + @("--arch","timm:densenet121+se","--opt","nadam","--lr","2e-3","--out","runs/paper_densenet_se_nadam"))
Run ($C + @("--arch","timm:vgg19_bn","--opt","adam","--lr","1e-4","--out","runs/vgg19_adam"))
Run ($C + @("--arch","timm:efficientnet_b0","--out","runs/efficientnet_b0"))
Run ($C + @("--arch","timm:mobilenetv2_100","--out","runs/mobilenetv2"))
Run ($C + @("--arch","timm:hrnet_w18","--out","runs/hrnet_w18"))
Run ($C + @("--arch","timm:convnext_tiny.fb_in22k_ft_in1k","--out","runs/convnext_tiny_plain"))
Run ($C + @("--arch","timm:convnext_tiny.fb_in22k_ft_in1k+se","--out","runs/convnext_tiny_se"))

# 3. Ablations
Run ($C + @("--arch","mcfnet","--cues","global,color,shape","--out","runs/abl_no_texture"))
Run ($C + @("--arch","mcfnet","--cues","global,texture,shape","--out","runs/abl_no_color"))
Run ($C + @("--arch","mcfnet","--cues","global,texture,color","--out","runs/abl_no_shape"))
Run ($C + @("--arch","mcfnet","--cues","global","--out","runs/abl_global_only"))
Run ($C + @("--arch","mcfnet","--no-mask","--out","runs/abl_no_mask"))
Run ($C + @("--arch","mcfnet","--cue-drop","0","--out","runs/abl_no_cuedrop"))

# 4. Paper-comparable 80/20 split
Run ($C + @("--arch","mcfnet","--split","holdout","--seeds","0,1,2,3,4","--out","runs/mcfnet_holdout"))
Run ($C + @("--arch","timm:vgg19_bn","--opt","adam","--lr","1e-4","--split","holdout","--seeds","0,1,2,3,4","--out","runs/vgg19_holdout"))

# 5. Tables
python compare.py runs/mcfnet runs/paper_densenet_se_nadam runs/vgg19_adam runs/efficientnet_b0 runs/mobilenetv2 runs/hrnet_w18 runs/convnext_tiny_plain runs/convnext_tiny_se | Tee-Object table_main.md
python compare.py runs/mcfnet runs/abl_no_texture runs/abl_no_color runs/abl_no_shape runs/abl_global_only runs/abl_no_mask runs/abl_no_cuedrop | Tee-Object table_ablation.md
