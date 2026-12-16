param(
    [string]$Profile = "training_auto",
    [string[]]$Experiments = @("E0", "E1", "E2", "E3", "E4", "E5", "E9"),
    [switch]$AuthorizeTraining,
    [switch]$NoResume,
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not $AuthorizeTraining) {
        throw "Classical ML training requires explicit -AuthorizeTraining on the training machine."
    }
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $VenvWin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        $PythonExe = if (Test-Path $VenvWin) { $VenvWin } else { "python" }
    }
    foreach ($Exp in $Experiments) {
        Write-Host "[CLASSICAL] Executing $Exp under profile=$Profile ..."
        $ArgsList = @("-B", "RUN.py", "--mode", "experiment", "--experiment", $Exp, "--profile", $Profile, "--authorize-training")
        if ($NoResume) { $ArgsList += "--no-resume" }
        & $PythonExe @ArgsList
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
