param(
    [string]$Profile = "training_auto",
    [switch]$AuthorizeTraining,
    [switch]$AuthorizeFinalEvaluation,
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not ($AuthorizeTraining -and $AuthorizeFinalEvaluation)) {
        throw "Final held-out test evaluation (E8 / Phase 10) requires BOTH -AuthorizeTraining AND -AuthorizeFinalEvaluation."
    }
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    Write-Host "[FINAL EVAL] Unlocking single-pass test evaluation (E8 / N=3,002)..."
    & $PythonExe -B RUN.py --mode experiment --experiment E8 --profile $Profile --authorize-training --authorize-final-evaluation
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "[FINAL EVAL] Rendering evaluation figures..."
    & $PythonExe -B RUN.py --mode visualize
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
