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
    & $PythonExe -B RUN.py --mode verify-acquisition
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PythonExe -B RUN.py --mode verify-dal
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
