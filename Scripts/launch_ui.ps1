param(
    [string]$PythonExe = "",
    [int]$Port = 8501
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    & $PythonExe -B -m streamlit run UI/dashboard_app.py --server.port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
