# Fine-tune DINOv2 ViT-B/14 on all four datasets with 3 seeds (RTX 5070, Windows PowerShell).
# Rough total: 3 seeds x ~1.5-2 h = ~5-6 h of GPU time. Results -> results\summary.csv
# ImageNet-30 has to be downloaded by hand first (README section 3); it is skipped if missing.
# If PowerShell blocks the script:  Set-ExecutionPolicy -Scope Process Bypass
$Model = "vitb14"
$Epochs = 10

foreach ($Seed in 0, 1, 2) {
    foreach ($Dataset in "imagenette", "cifar10", "cifar100", "imagenet30") {
        if ($Dataset -eq "imagenet30" -and -not (Test-Path "data\imagenet-30")) {
            Write-Host "skipping imagenet30 (data\imagenet-30 not found)"
            continue
        }
        Write-Host "=== $Dataset  $Model  seed $Seed ==="
        python finetune_dinov2.py --dataset $Dataset --model $Model --epochs $Epochs --seed $Seed
        if ($LASTEXITCODE -ne 0) { throw "run failed: $Dataset seed $Seed" }
    }
}
