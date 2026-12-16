param(
    [string]$Profile = "training_auto",
    [switch]$AuthorizeTraining,
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not $AuthorizeTraining) {
        throw "Resuming training requires explicit -AuthorizeTraining on the training machine."
    }
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    foreach ($Exp in @("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E9", "FREEZE_E8")) {
        Write-Host "[RESUME] Continuing $Exp (reusing completed checkpoints & mid-run progress)..."
        & $PythonExe -B RUN.py --mode experiment --experiment $Exp --profile $Profile --authorize-training
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
