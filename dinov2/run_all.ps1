# Fine-tune DINOv2 ViT-B/14 on all datasets x 3 seeds, split into 4 batches of ~1.5 h (RTX 5070, Windows).
# Batch sizes use the speed measured on this PC (~250 img/s for ViT-B):
#   Imagenette ~8 min/run, ImageNet-30 ~28 min/run, CIFAR-10/100 ~37 min/run.
#
#   .\run_all.ps1 -Batch 1      ImageNet-30 seeds 0,1,2                           (~1 h 25 min)
#   .\run_all.ps1 -Batch 2      Imagenette seeds 0,1,2 + CIFAR-10 seeds 0,1       (~1 h 35 min)
#   .\run_all.ps1 -Batch 3      CIFAR-10 seed 2 + CIFAR-100 seed 0                (~1 h 15 min)
#   .\run_all.ps1 -Batch 4      CIFAR-100 seeds 1,2                               (~1 h 15 min)
#   .\run_all.ps1               all four (~5.5 h)
#
# Runs that already finished are SKIPPED (also ones run by hand with the same settings),
# so an interrupted batch can simply be started again, and finished batches end in seconds.
# ImageNet-30 must be downloaded by hand first (README section 3); it is skipped if missing.
# If PowerShell blocks the script:  Set-ExecutionPolicy -Scope Process Bypass
param([string]$Batch = "all")

$Model = "vitb14"
$Epochs = 10
# each entry = "dataset:seed"
$Batches = [ordered]@{
    "1" = @("imagenet30:0", "imagenet30:1", "imagenet30:2")
    "2" = @("imagenette:0", "imagenette:1", "imagenette:2", "cifar10:0", "cifar10:1")
    "3" = @("cifar10:2", "cifar100:0")
    "4" = @("cifar100:1", "cifar100:2")
}

if ($Batch -eq "all") { $Selected = @($Batches.Keys) }
elseif ($Batches.Contains($Batch)) { $Selected = @($Batch) }
else { throw "Unknown batch '$Batch'. Use 1, 2, 3, 4 or all." }

$Start = Get-Date
foreach ($B in $Selected) {
    Write-Host "################ BATCH $B : $($Batches[$B] -join ', ') ################"
    foreach ($Job in $Batches[$B]) {
        $Dataset, $Seed = $Job.Split(":")
        if ($Dataset -eq "imagenet30" -and -not (Test-Path "data\imagenet-30")) {
            Write-Host "skipping imagenet30 (data\imagenet-30 not found)"
            continue
        }
        Write-Host "=== $Dataset  $Model  seed $Seed  ($([int]((Get-Date) - $Start).TotalMinutes) min into this session) ==="
        python finetune_dinov2.py --dataset $Dataset --model $Model --epochs $Epochs --seed $Seed --skip-if-done
        if ($LASTEXITCODE -ne 0) { throw "run failed: $Dataset seed $Seed" }
    }
}
Write-Host "Done in $([int]((Get-Date) - $Start).TotalMinutes) min."
