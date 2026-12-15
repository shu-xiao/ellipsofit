<#
.SYNOPSIS
    Build ellipsofit Windows 7 SP1 x64 offline portable package (Embeddable Python 3.8.10 x64).

.DESCRIPTION
    Run from the ellipsofit repository root on Windows 10/11 x64:
        powershell -ExecutionPolicy Bypass -File .\build_win7_portable.ps1
        powershell -ExecutionPolicy Bypass -File .\build_win7_portable.ps1 -BrowserDir "C:\path\to\chromium-109-x64" -IncludePandas:$false

.PARAMETER BrowserDir
    Optional path to an unpacked portable Chromium 109 x64 directory (containing chrome.exe).
    When provided, it is copied into dist\ellipsofit\browser\.

.PARAMETER IncludePandas
    Include pandas==2.0.3 (default: $false to save ~35 MB; core uses _NumpyTable fallback).

.PARAMETER SkipZip
    Skip creating dist\ellipsofit-win7-x64-portable.zip.
#>
[CmdletBinding()]
param(
    [string]$BrowserDir = "",
    [switch]$IncludePandas = $false,
    [switch]$SkipZip = $false
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot = (Get-Location).Path
$DistDir  = Join-Path $RepoRoot "dist\ellipsofit"
$CacheDir = Join-Path $RepoRoot "dist\_cache"
$PyDir    = Join-Path $DistDir "python"

$PyVersion = "3.8.10"
$PyZipUrl  = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/pip/3.8/get-pip.py"
$PlotlyVer = "2.35.2"
$PlotlyUrl = "https://cdn.plot.ly/plotly-basic-$PlotlyVer.min.js"

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $PyDir | Out-Null

function Get-CachedFile([string]$Url, [string]$OutName) {
    $dest = Join-Path $CacheDir $OutName
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $Url ..."
        Invoke-WebRequest -Uri $Url -OutFile $dest -UseBasicParsing
    }
    return $dest
}

# 1. Embeddable Python 3.8.10 x64
$pyZip = Get-CachedFile $PyZipUrl "python-$PyVersion-embed-amd64.zip"
Expand-Archive -Path $pyZip -DestinationPath $PyDir -Force

# Enable site-packages and add parent repo directory (..)
$pthFile = Join-Path $PyDir "python38._pth"
$pthLines = Get-Content $pthFile | ForEach-Object {
    if ($_ -match "^#\s*import site") { "import site" } else { $_ }
}
if ($pthLines -notcontains "..") {
    $pthLines = @("..") + $pthLines
}
Set-Content -Path $pthFile -Value $pthLines -Encoding ASCII

# 2. Bootstrap pip inside the embeddable Python and install Win7-compatible wheels
$pyExe  = Join-Path $PyDir "python.exe"
$getPip = Get-CachedFile $GetPipUrl "get-pip-3.8.py"
& $pyExe $getPip --no-warn-script-location

$packages = @(
    "numpy==1.24.4",
    "scipy==1.10.1",
    "PyYAML",
    "lmfit",
    "tmm",
    "uncertainties"
)
if ($IncludePandas) {
    $packages += "pandas==2.0.3"
}

Write-Host "Installing Python dependencies into embeddable Python..."
& $pyExe -m pip install --no-cache-dir --no-warn-script-location @packages

# Strip pip/setuptools/wheel to reduce package size
& $pyExe -m pip uninstall -y pip setuptools wheel | Out-Null
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue `
    (Join-Path $PyDir "Scripts"), `
    (Join-Path $PyDir "Lib\site-packages\pip*"), `
    (Join-Path $PyDir "Lib\site-packages\setuptools*"), `
    (Join-Path $PyDir "Lib\site-packages\wheel*")

# 3. Copy plaintext source trees (excluding __pycache__ and .pyc)
foreach ($folder in @("ellipsometry", "webapp", "materials")) {
    $src = Join-Path $RepoRoot $folder
    $dst = Join-Path $DistDir $folder
    Copy-Item -Path $src -Destination $dst -Recurse -Force
    Get-ChildItem -Path $dst -Recurse -Force -Include "__pycache__","*.pyc","*.pyo" |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
# Remove browser-only / build-only helpers not needed by desktop package
Remove-Item -Force -ErrorAction SilentlyContinue `
    (Join-Path $DistDir "webapp\worker.js"), `
    (Join-Path $DistDir "webapp\build_bundle.py")

# 4. Offline Plotly
$plotlyFile = Get-CachedFile $PlotlyUrl "plotly-basic-$PlotlyVer.min.js"
Copy-Item -Path $plotlyFile -Destination (Join-Path $DistDir "webapp\plotly-basic.min.js") -Force

# 5. Optional bundled Chromium 109 x64
if ($BrowserDir -ne "") {
    if (-not (Test-Path (Join-Path $BrowserDir "chrome.exe"))) {
        throw "chrome.exe not found in BrowserDir: $BrowserDir"
    }
    Write-Host "Copying bundled Chromium 109 from $BrowserDir ..."
    Copy-Item -Path $BrowserDir -Destination (Join-Path $DistDir "browser") -Recurse -Force
} else {
    Write-Warning "BrowserDir not provided; dist\ellipsofit\browser\ was skipped. Copy Chromium 109 x64 there before zipping for offline Win7."
}

# 6. Compile minimal no-console launcher ellipsofit.exe (if compiler & source exist)
$launcherSrc = Join-Path $RepoRoot "ellipsofit_launcher.c"
$launcherExe = Join-Path $DistDir "ellipsofit.exe"
if (Test-Path $launcherSrc) {
    if (Get-Command cl -ErrorAction SilentlyContinue) {
        Write-Host "Compiling ellipsofit.exe with MSVC cl..."
        & cl /nologo /O2 /W4 /DUNICODE /D_UNICODE $launcherSrc "/Fe:$launcherExe" user32.lib /link /SUBSYSTEM:WINDOWS
        Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $RepoRoot "ellipsofit_launcher.obj")
    } elseif (Get-Command gcc -ErrorAction SilentlyContinue) {
        Write-Host "Compiling ellipsofit.exe with MinGW gcc..."
        & gcc -O2 -Wall -municode -mwindows $launcherSrc -o $launcherExe -luser32
    } else {
        Write-Warning "No C compiler (cl/gcc) found in PATH; compile ellipsofit_launcher.c manually and place ellipsofit.exe into dist\ellipsofit\."
    }
}

# 7. Quick import sanity check using the bundled Python
Write-Host "Running import sanity check with bundled Python..."
& $pyExe -c "import numpy, scipy, lmfit, tmm, yaml; import ellipsometry.core.fitter; import webapp.desktop; print('Bundled Python check OK')"

# 8. Package portable ZIP
if (-not $SkipZip) {
    $zipOut = Join-Path $RepoRoot "dist\ellipsofit-win7-x64-portable.zip"
    if (Test-Path $zipOut) { Remove-Item -Force $zipOut }
    Write-Host "Creating $zipOut ..."
    Compress-Archive -Path $DistDir -DestinationPath $zipOut -CompressionLevel Optimal
    Write-Host "Done: $zipOut"
}
foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.txt")) { if (Test-Path (Join-Path $RepoRoot $f)) { Copy-Item (Join-Path $RepoRoot $f) $DistDir -Force } }
