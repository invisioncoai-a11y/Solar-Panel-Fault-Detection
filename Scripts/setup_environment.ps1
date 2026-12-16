param(
    [ValidateSet("cpu", "cu121", "cu118", "cu124")]
    [string]$PyTorchMode = "cpu",
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not (Test-Path $VenvDir)) {
        Write-Host "[SETUP] Creating virtual environment at $VenvDir ..."
        & $PythonExe -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $VenvPy = Join-Path $ProjectRoot "$VenvDir\Scripts\python.exe"
    if (-not (Test-Path $VenvPy)) {
        $VenvPy = Join-Path $ProjectRoot "$VenvDir/bin/python"
    }
    & $VenvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($PyTorchMode -eq "cpu") {
        & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    } else {
        & $VenvPy -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$PyTorchMode"
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $VenvPy -m pip install -r requirements_dev.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "[SETUP] Environment setup complete."
} finally {
    Pop-Location
}
