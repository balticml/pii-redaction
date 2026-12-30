# Publish the model to the Hugging Face Hub, from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts/publish-model.ps1
#
# balticml/mmbert-small-pii-redaction v1.0.0: the int8 export with the pruned tokenizer, and the
# model card (on main, every run: a card can change after its tag). Needs `hf auth login` with
# write access to balticml and the export made by the steps in README. Safe to run again: an
# existing tag is skipped, an unchanged card makes no commit.
$ErrorActionPreference = "Stop"

function Invoke-Hf {
    $ErrorActionPreference = "Continue"  # hf writes progress to stderr; the exit code decides
    & hf @args
    if ($LASTEXITCODE -ne 0) { throw "hf $($args -join ' ') failed with exit code $LASTEXITCODE" }
}

$repo = "balticml/mmbert-small-pii-redaction"
$dir = "artifacts/mmbert-small-pii-redaction"
$tag = "v1.0.0"
if (-not (Test-Path "$dir/onnx/model_quantized.onnx")) { throw "missing ${dir}: run pii-export first" }

Write-Host "Logged in as:"
Invoke-Hf auth whoami
Invoke-Hf repos create $repo --repo-type model --exist-ok

$ErrorActionPreference = "Continue"
$tags = & hf repos tag list $repo 2>$null | Select-Object -Skip 1 | ForEach-Object { ($_ -split "\s+")[0] }
$ErrorActionPreference = "Stop"
if ($tags -contains $tag) {
    Write-Host "$repo ${tag}: already published, skipped"
} else {
    Invoke-Hf upload $repo $dir . --repo-type model `
        --exclude export.json --exclude parity.json --exclude onnx/model.onnx --exclude tokenizer.full.json `
        --commit-message "12 layers, int8, pruned tokenizer"
    Invoke-Hf repos tag create $repo $tag
    Write-Host "$repo ${tag}: uploaded and tagged"
}
Invoke-Hf upload $repo MODEL_CARD.md README.md --repo-type model --commit-message "Model card"
