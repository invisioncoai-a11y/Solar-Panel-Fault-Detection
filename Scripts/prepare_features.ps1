param(
    [string]$Profile = "training_auto",
    [switch]$AuthorizeTraining,
    [switch]$NoResume,
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not $AuthorizeTraining) {
        throw "Feature matrix extraction requires explicit -AuthorizeTraining on the training machine."
    }
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    $ArgsList = @("-B", "RUN.py", "--mode", "prepare-features", "--profile", $Profile, "--authorize-training")
    if ($NoResume) { $ArgsList += "--no-resume" }
    & $PythonExe @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
