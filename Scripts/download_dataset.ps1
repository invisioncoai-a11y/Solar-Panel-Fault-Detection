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

    $ArchiveRel = "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip"
    $ArchivePath = Join-Path $ProjectRoot $ArchiveRel
    $ExtractRoot = Join-Path $ProjectRoot "dataset/InfraredSolarModules/extracted"
    $DatasetSub = Join-Path $ExtractRoot "InfraredSolarModules"
    $ExpectedSha = "b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e"
    $SourceUrl = "https://github.com/RaptorMaps/InfraredSolarModules/raw/master/2020-02-14_InfraredSolarModules.zip"

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ArchivePath) | Out-Null

    if (-not (Test-Path $ArchivePath)) {
        Write-Host "[DATASET] Downloading InfraredSolarModules archive from RaptorMaps GitHub..."
        Invoke-WebRequest -Uri $SourceUrl -OutFile $ArchivePath -UseBasicParsing
    } else {
        Write-Host "[DATASET] Using existing local archive: $ArchiveRel"
    }

    $ActualSha = (Get-FileHash -Algorithm SHA256 -Path $ArchivePath).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "Archive SHA-256 mismatch! Expected $ExpectedSha, got $ActualSha"
    }
    Write-Host "[DATASET] Archive SHA-256 verified: $ActualSha"

    if (-not (Test-Path (Join-Path $DatasetSub "module_metadata.json"))) {
        Write-Host "[DATASET] Extracting archive to dataset/InfraredSolarModules/extracted/..."
        New-Item -ItemType Directory -Force -Path $ExtractRoot | Out-Null
        Expand-Archive -Path $ArchivePath -DestinationPath $ExtractRoot -Force
    } else {
        Write-Host "[DATASET] Extracted dataset already present at dataset/InfraredSolarModules/extracted/InfraredSolarModules"
    }

    & $PythonExe -B RUN.py --mode verify-acquisition
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PythonExe -B RUN.py --mode verify-dal
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
