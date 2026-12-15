param([switch]$Shutdown)
cd C:\mcfnet; .\venv\Scripts\Activate.ps1; $env:PYTHONUNBUFFERED = "1"
while (Get-Process python -ErrorAction SilentlyContinue) { Write-Host "waiting for running training..."; Start-Sleep 60 }
$C = @("--data","C:\datasets\date_fruits","--robust","--seeds","0","--workers","2","--resume")
function T($name, $extra) { python train.py @C @extra --out "runs/$name" *>&1 | Tee-Object -Append "logs_$name.txt" }

T "vgg19_adam"              @("--arch","timm:vgg19_bn","--opt","adam","--lr","1e-4")
T "convnext_tiny_plain"     @("--arch","timm:convnext_tiny.fb_in22k_ft_in1k")
T "paper_densenet_se_nadam" @("--arch","timm:densenet121+se","--opt","nadam","--lr","2e-3")

python compare.py runs/mcfnet runs/vgg19_adam runs/convnext_tiny_plain runs/paper_densenet_se_nadam | Tee-Object table_main.md
if ($Shutdown) { shutdown /s /t 120 }
