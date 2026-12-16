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

# Every download is checked before use; a mismatch deletes the file and stops the build.
$PyVersion = "3.8.10"
$PyZipUrl  = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-embed-amd64.zip"
# python.org publishes only MD5 for 3.8.10 (release page); python.exe is also checked for the PSF signature below.
$PyZipMd5  = "3acb1d7d9bde5a79f840167b166bb633"
# pip is bootstrapped from its PyPI wheel (immutable, SHA256 from https://pypi.org/pypi/pip/24.3.1/json)
# instead of get-pip.py, whose URL is replaced in place by upstream and cannot be pinned.
$PipVer    = "24.3.1"
$PipUrl    = "https://files.pythonhosted.org/packages/ef/7d/500c9ad20238fcfcb4cb9243eede163594d7020ce87bd9610c9e02771876/pip-$PipVer-py3-none-any.whl"
$PipSha256 = "3790624780082365f47549d032f3770eeb2b1e8bd1f7b2e02dace1afa361b4ed"
# Same file as npm package plotly.js-basic-dist-min@2.35.2 (npm integrity checked); same SHA384 as the SRI in webapp/index.html.
$PlotlyVer = "2.35.2"
$PlotlyUrl = "https://cdn.jsdelivr.net/npm/plotly.js-basic-dist-min@$PlotlyVer/plotly-basic.min.js"
$PlotlySha256 = "138c2e81014b979dc00867a93da55b7605a17495ee78dd7afb433b7f021dfcfa"

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $PyDir | Out-Null

function Get-VerifiedFile([string]$Url, [string]$OutName, [string]$Hash, [string]$Algorithm = "SHA256") {
    # Cached files are re-checked too, so a tampered or truncated cache never gets used.
    $dest = Join-Path $CacheDir $OutName
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $Url ..."
        Invoke-WebRequest -Uri $Url -OutFile $dest -UseBasicParsing
    }
    $actual = (Get-FileHash -Path $dest -Algorithm $Algorithm).Hash.ToLowerInvariant()
    if ($actual -ne $Hash.ToLowerInvariant()) {
        Remove-Item -Force $dest
        throw "$Algorithm mismatch for $OutName (expected $Hash, got $actual). File deleted; build stopped."
    }
    Write-Host "Verified $OutName ($Algorithm)"
    return $dest
}

# 1. Embeddable Python 3.8.10 x64
$pyZip = Get-VerifiedFile $PyZipUrl "python-$PyVersion-embed-amd64.zip" $PyZipMd5 "MD5"
Write-Host ("python-$PyVersion-embed-amd64.zip SHA256: " + (Get-FileHash -Path $pyZip -Algorithm SHA256).Hash.ToLowerInvariant())
Expand-Archive -Path $pyZip -DestinationPath $PyDir -Force
$pySig = Get-AuthenticodeSignature -FilePath (Join-Path $PyDir "python.exe")
if ($pySig.Status -ne "Valid" -or $pySig.SignerCertificate.Subject -notmatch "Python Software Foundation") {
    throw "python.exe is not validly signed by the Python Software Foundation (status: $($pySig.Status)). Build stopped."
}

# Enable site-packages and add parent repo directory (..)
$pthFile = Join-Path $PyDir "python38._pth"
$pthLines = Get-Content $pthFile | ForEach-Object {
    if ($_ -match "^#\s*import site") { "import site" } else { $_ }
}
if ($pthLines -notcontains "..") {
    $pthLines = @("..") + $pthLines
}
Set-Content -Path $pthFile -Value $pthLines -Encoding ASCII

# 2. Install Win7-compatible wheels with a pip run straight from its verified wheel
#    (pip itself is not installed into the package). requirements-win7*.txt pin every
#    wheel with its SHA256; --require-hashes makes pip refuse anything else.
$pyExe  = Join-Path $PyDir "python.exe"
$pipWhl = Get-VerifiedFile $PipUrl "pip-$PipVer-py3-none-any.whl" $PipSha256
$pipDir = Join-Path $CacheDir "pip-$PipVer"
if (Test-Path $pipDir) { Remove-Item -Recurse -Force $pipDir }
$pipZip = Join-Path $CacheDir "pip-$PipVer.zip"
Copy-Item -Path $pipWhl -Destination $pipZip -Force
Expand-Archive -Path $pipZip -DestinationPath $pipDir -Force
Remove-Item -Force $pipZip

$reqArgs = @("-r", (Join-Path $RepoRoot "requirements-win7.txt"))
if ($IncludePandas) {
    $reqArgs += @("-r", (Join-Path $RepoRoot "requirements-win7-pandas.txt"))
}

Write-Host "Installing Python dependencies into embeddable Python..."
$pipBoot = "import sys; sys.path.insert(0, sys.argv.pop(1)); from pip._internal.cli.main import main; sys.exit(main())"
& $pyExe -c $pipBoot $pipDir install --require-hashes --only-binary=:all: --no-cache-dir --no-warn-script-location @reqArgs
if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)" }

# Make sure no pip/setuptools/wheel ends up in the package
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
$plotlyFile = Get-VerifiedFile $PlotlyUrl "plotly-basic-$PlotlyVer.min.js" $PlotlySha256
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
        if ($LASTEXITCODE -ne 0) { throw "cl failed (exit $LASTEXITCODE)" }
        Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $RepoRoot "ellipsofit_launcher.obj")
    } elseif (Get-Command gcc -ErrorAction SilentlyContinue) {
        Write-Host "Compiling ellipsofit.exe with MinGW gcc..."
        & gcc -O2 -Wall -municode -mwindows $launcherSrc -o $launcherExe -luser32
        if ($LASTEXITCODE -ne 0) { throw "gcc failed (exit $LASTEXITCODE)" }
    } else {
        Write-Warning "No C compiler (cl/gcc) found in PATH; compile ellipsofit_launcher.c manually and place ellipsofit.exe into dist\ellipsofit\."
    }
}

# 7. Quick import sanity check using the bundled Python
Write-Host "Running import sanity check with bundled Python..."
& $pyExe -c "import numpy, scipy, lmfit, tmm, yaml; import ellipsometry.core.fitter; import webapp.desktop; print('Bundled Python check OK')"
if ($LASTEXITCODE -ne 0) { throw "bundled Python import check failed (exit $LASTEXITCODE)" }

# 7b. License files go into dist before zipping (GPL-3.0 + third-party notices must ship inside the ZIP)
foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.txt")) {
    $src = Join-Path $RepoRoot $f
    if (-not (Test-Path $src)) { throw "$f not found in repo root; refusing to package without license files" }
    Copy-Item $src $DistDir -Force
}

# 8. Package portable ZIP
if (-not $SkipZip) {
    $zipOut = Join-Path $RepoRoot "dist\ellipsofit-win7-x64-portable.zip"
    if (Test-Path $zipOut) { Remove-Item -Force $zipOut }
    Write-Host "Creating $zipOut ..."
    Compress-Archive -Path $DistDir -DestinationPath $zipOut -CompressionLevel Optimal
    Write-Host "Done: $zipOut"
}
