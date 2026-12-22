# SVM on frozen DINOv2 ViT-B/14 features, on the RTX 5070 PC (Windows).
#
#   .\run_svm.ps1                       all datasets
#   .\run_svm.ps1 -Dataset cifar100     one dataset
#
# Per dataset: linear SVM (CLS and CLS+avg features) + RBF SVM (CLS, 10k training subset).
# Feature extraction and the linear SVM run on the GPU, the RBF SVM on the CPU.
# Features are cached in features\, and jobs already in results\summary_svm.csv are SKIPPED,
# so an interrupted run can simply be started again.
param([string]$Dataset = "all")

$Model = "vitb14"
if ($Dataset -eq "all") { $Datasets = "imagenette", "cifar10", "cifar100", "imagenet30" }
else { $Datasets = @($Dataset) }

$Start = Get-Date
foreach ($D in $Datasets) {
    if ($D -eq "imagenet30" -and -not (Test-Path "data\imagenet-30")) {
        Write-Host "skipping imagenet30 (data\imagenet-30 not found)"
        continue
    }
    Write-Host "################ SVM: $D  ($([int]((Get-Date) - $Start).TotalMinutes) min into this session) ################"
    python svm_dinov2.py --dataset $D --model $Model --head-input cls --methods linear rbf --skip-if-done
    if ($LASTEXITCODE -ne 0) { throw "run failed: $D cls" }
    python svm_dinov2.py --dataset $D --model $Model --head-input "cls+avg" --methods linear --skip-if-done
    if ($LASTEXITCODE -ne 0) { throw "run failed: $D cls+avg" }
}
Write-Host "Done in $([int]((Get-Date) - $Start).TotalMinutes) min. Results: results\summary_svm.csv"
