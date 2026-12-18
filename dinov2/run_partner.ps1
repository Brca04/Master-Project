# PARTNER'S PART: linear probe + kNN on frozen DINOv2 ViT-B/14 features, all datasets (Windows).
#
#   .\run_partner.ps1                     all datasets
#   .\run_partner.ps1 -Dataset cifar10    one dataset
#
# Step 1 extracts and caches the features (the only slow part, done once per dataset).
# Step 2 runs the linear probe + kNN for CLS and CLS+avg features, 3 seeds each
#        (the seed changes the validation split and the probe's initialisation).
# ImageNet-30 must be downloaded by hand first (PARTNER.md); it is skipped if missing.
param([string]$Dataset = "all")

$Model = "vitb14"
$Seeds = 0, 1, 2
$Heads = "cls", "cls+avg"
if ($Dataset -eq "all") { $Datasets = "imagenette", "cifar10", "cifar100", "imagenet30" }
else { $Datasets = @($Dataset) }

$Start = Get-Date
foreach ($D in $Datasets) {
    if ($D -eq "imagenet30" -and -not (Test-Path "data\imagenet-30")) {
        Write-Host "skipping imagenet30 (data\imagenet-30 not found, see PARTNER.md)"
        continue
    }
    Write-Host "################ $D : extracting features ($([int]((Get-Date) - $Start).TotalMinutes) min) ################"
    python probe_knn_dinov2.py --dataset $D --model $Model --extract-only
    if ($LASTEXITCODE -ne 0) { throw "feature extraction failed: $D" }
    foreach ($H in $Heads) {
        foreach ($S in $Seeds) {
            Write-Host "=== $D  $H  seed $S ==="
            python probe_knn_dinov2.py --dataset $D --model $Model --head-input $H --seed $S
            if ($LASTEXITCODE -ne 0) { throw "run failed: $D $H seed $S" }
        }
    }
}
python collect_results.py
Write-Host "Done in $([int]((Get-Date) - $Start).TotalMinutes) min."
