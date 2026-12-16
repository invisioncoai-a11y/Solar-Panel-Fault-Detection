param(
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    & $PythonExe -B -m unittest Tests.test_architecture_contracts Tests.test_dal_leakage_invariants Tests.test_phase6_features Tests.test_evaluation_metrics Tests.test_models_and_training Tests.test_handover_readiness -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PythonExe -B RUN.py --mode verify-transfer
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
