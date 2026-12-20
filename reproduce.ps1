# Windows version of reproduce.sh.  Usage:  .\reproduce.ps1 C:\datasets\date_fruits
param([Parameter(Mandatory=$true)][string]$Data)
$ErrorActionPreference = "Stop"
$C = @("--data",$Data,"--splits","splits/splits.json","--seeds","0","--robust","--resume","--cache-dir","cache","--workers","2")
$CNX = "convnext_tiny.fb_in22k_ft_in1k"
function Run($out, $extra) { python train.py @C --out "runs/$out" @extra; if ($LASTEXITCODE -ne 0) { throw "$out failed" } }
Run kg_convnext_plain       @("--arch","timm:$CNX")
Run kg_convnext_gem         @("--arch","timm:$CNX+gem")
Run kg_efficientnet_b0      @("--arch","timm:efficientnet_b0")
Run kg_mobilenetv2          @("--arch","timm:mobilenetv2_100")
Run vgg19_adam              @("--arch","timm:vgg19_bn","--opt","adam","--lr","1e-4")
Run paper_densenet_se_nadam @("--arch","timm:densenet121+se","--opt","nadam","--lr","2e-3")
Run kg_vgg19_common         @("--arch","timm:vgg19_bn")
Run kg_densenet_se_common   @("--arch","timm:densenet121+se")
Run mcfnet                  @("--arch","mcfnet")
Run abl_no_shape            @("--arch","mcfnet","--cues","global,texture,color")
Run abl_no_color            @("--arch","mcfnet","--cues","global,texture,shape")
Run v2_no_texture           @("--arch","mcfnet","--cues","global,color")
Run v2_no_mask              @("--arch","mcfnet","--cues","global,texture,color","--no-mask")
Run v3_global_texture       @("--arch","mcfnet","--cues","global,texture","--no-mask")
Run v3_global_only          @("--arch","mcfnet","--cues","global","--no-mask")
Run convnext_tiny_plain     @("--arch","timm:$CNX")
