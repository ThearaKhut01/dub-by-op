# scripts/build_installer.ps1
# Dub by OP -- ONNX-First Lite Windows Build via PyInstaller --onedir + Inno Setup / NSIS

param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe",
    [string]$Version = "1.0.0",
    [switch]$SkipInstaller,
    [switch]$FullPyTorch,
    [switch]$BundleGateways
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$EditionTag = if ($FullPyTorch) { "full" } else { "lite" }
$EditionLabel = if ($FullPyTorch) { "Full PyTorch Windows x64" } else { "ONNX-First Lite Windows x64" }
Write-Host "=== Building Dub by OP v$Version ($EditionLabel) ===" -ForegroundColor Cyan

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found at $PythonExe. Create .venv with Python 3.12 first."
}

# Ensure PyInstaller is available
& $PythonExe -m pip install --quiet pyinstaller

# Ensure Edge TTS (WARP) engine dependencies are present: SOCKS5 proxy connector + edge-tts 7.4.3+
& $PythonExe -m pip install --quiet --disable-pip-version-check "edge-tts>=7.4.3" "aiohttp-socks>=0.8.0"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install Edge TTS (WARP) dependencies (edge-tts>=7.4.3, aiohttp-socks>=0.8.0)."
}
& $PythonExe -c "import aiohttp_socks, certifi, importlib.metadata as m; import app.core.local_gateways, app.engines.translator, app.ui.providers_dialog, app.ui.main_window; print('Core + WARP + Local Gateways imports OK | edge-tts', m.version('edge-tts'), '| aiohttp-socks', m.version('aiohttp-socks'))"
if ($LASTEXITCODE -ne 0) {
    throw "Pre-build import verification failed (Edge TTS WARP / Local AI Gateways / certifi). Check .venv packages."
}

# Optional: pre-stage official 9Router + Gemini Web2API under tools\ when -BundleGateways is passed
$ExtraDataArgs = @()
if ($BundleGateways) {
    Write-Host "Pre-staging official Local AI Gateways into tools\ (-BundleGateways)..." -ForegroundColor Cyan
    & $PythonExe -c "from pathlib import Path; from app.core.local_gateways import LocalGatewayManager, GATEWAY_9ROUTER, GATEWAY_GEMINI_WEB2API; m = LocalGatewayManager(Path('tools')); p1 = m.install_gateway(GATEWAY_9ROUTER); p2 = m.install_gateway(GATEWAY_GEMINI_WEB2API); print('Staged gateways:', p1, '|', p2)"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed staging official gateways into tools\. Ensure Node.js/npm and internet access are available."
    }
}
if (Test-Path "tools\9router") {
    Write-Host "Bundling pre-staged 9Router from tools\9router" -ForegroundColor Green
    $ExtraDataArgs += @("--add-data", "tools\9router;tools\9router")
}
if (Test-Path "tools\gemini-web2api") {
    Write-Host "Bundling pre-staged Gemini Web2API from tools\gemini-web2api" -ForegroundColor Green
    $ExtraDataArgs += @("--add-data", "tools\gemini-web2api;tools\gemini-web2api")
}

# Locate FFmpeg + FFprobe essentials to bundle alongside the app
$FfmpegBin = (Get-Command ffmpeg.exe -ErrorAction SilentlyContinue).Source
$FfprobeBin = (Get-Command ffprobe.exe -ErrorAction SilentlyContinue).Source
$AddBinArgs = @()
if ($FfmpegBin -and (Test-Path $FfmpegBin)) {
    Write-Host "Bundling ffmpeg: $FfmpegBin" -ForegroundColor Green
    $AddBinArgs += @("--add-binary", "$FfmpegBin;ffmpeg")
}
if ($FfprobeBin -and (Test-Path $FfprobeBin)) {
    Write-Host "Bundling ffprobe: $FfprobeBin" -ForegroundColor Green
    $AddBinArgs += @("--add-binary", "$FfprobeBin;ffmpeg")
}

# Clean previous build outputs
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist\Dub by OP") { Remove-Item -Recurse -Force "dist\Dub by OP" }

# Exclude heavy optional packages in Lite mode; keep PyTorch/Demucs/Transformers when -FullPyTorch is set
if ($FullPyTorch) {
    $Excludes = @(
        "matplotlib", "pandas", "PIL.ImageTk", "tkinter", "pytest", "IPython"
    )
    $ExtraFullArgs = @(
        "--collect-data", "demucs",
        "--collect-submodules", "demucs",
        "--collect-data", "transformers",
        "--hidden-import", "transformers.models.wav2vec2"
    )
} else {
    $Excludes = @(
        "torch", "torchvision", "torchaudio", "transformers", "demucs",
        "matplotlib", "pandas", "PIL.ImageTk", "tkinter", "pytest", "IPython"
    )
    $ExtraFullArgs = @()
}
$ExcludeArgs = @()
foreach ($ex in $Excludes) {
    $ExcludeArgs += @("--exclude-module", $ex)
}

$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--onedir",
    "--windowed",
    "--name", "Dub by OP",
    "--icon", "app\assets\app_icon.ico",
    "--add-data", "app\assets;app\assets",
    "--collect-data", "sherpa_onnx",
    "--collect-binaries", "sherpa_onnx",
    "--collect-binaries", "onnxruntime",
    "--collect-binaries", "ctranslate2",
    "--collect-binaries", "soundfile",
    "--collect-data", "soundfile",
    "--collect-data", "faster_whisper",
    "--collect-data", "certifi",
    "--collect-data", "qfluentwidgets",
    "--collect-submodules", "qfluentwidgets",
    "--collect-submodules", "qframelesswindow",
    "--collect-all", "playwright",
    "--collect-binaries", "llama_cpp",
    "--collect-data", "llama_cpp",
    "--collect-submodules", "llama_cpp",
    "--collect-submodules", "local_api_server",
    "--collect-submodules", "uvicorn",
    "--collect-submodules", "h2",
    "--collect-submodules", "cryptography",
    "--hidden-import", "keyring.backends.Windows",
    "--hidden-import", "edge_tts",
    "--collect-submodules", "edge_tts",
    "--hidden-import", "aiohttp_socks",
    "--hidden-import", "python_socks",
    "--collect-submodules", "aiohttp_socks",
    "--collect-submodules", "python_socks",
    "--hidden-import", "app.core.local_gateways",
    "--hidden-import", "app.core.local_server_bridge",
    "--hidden-import", "app.engines.edge_warp_tts_engine",
    "--hidden-import", "app.engines.tts_registry",
    "--hidden-import", "app.ui.timeline_widget",
    "--hidden-import", "safetensors",
    "--hidden-import", "safetensors.numpy",
    "--hidden-import", "pydantic",
    "--hidden-import", "fastapi",
    "--hidden-import", "httpx",
    "--hidden-import", "diskcache",
    "--hidden-import", "certifi"
) + $ExtraFullArgs + $ExtraDataArgs + $ExcludeArgs + $AddBinArgs + @("app\main.py")

Write-Host "Running PyInstaller --onedir..." -ForegroundColor Yellow
& $PythonExe @PyInstallerArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$DistDir = Join-Path $RepoRoot "dist\Dub by OP"
$SizeMB = [math]::Round(((Get-ChildItem -Recurse $DistDir | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "PyInstaller bundle ready: $DistDir ($SizeMB MB uncompressed)" -ForegroundColor Green

if ($SkipInstaller) {
    Write-Host "SkipInstaller set -- skipping Inno Setup / NSIS step." -ForegroundColor Yellow
    exit 0
}

# Generate Inno Setup script (.iss)
$IssPath = Join-Path $RepoRoot "build\dub_by_op.iss"
$IssContent = @"
[Setup]
AppId={{7B6E6E15-9C7C-4D31-9B18-4D9A2F8B41E0}}
AppName=Dub by OP
AppVersion=$Version
AppPublisher=OP Studio
AppMutex=OPStudio.DubByOP.SingleInstanceMutex
DefaultDirName={autopf}\Dub by OP
DefaultGroupName=Dub by OP
OutputDir=$RepoRoot\dist
OutputBaseFilename=DubByOP-Setup-$Version-win64-$EditionTag
Compression=lzma2/max
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
SetupIconFile=$RepoRoot\app\assets\app_icon.ico

[Files]
Source: "$DistDir\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Dub by OP"; Filename: "{app}\Dub by OP.exe"
Name: "{autodesktop}\Dub by OP"; Filename: "{app}\Dub by OP.exe"

[Run]
Filename: "{app}\Dub by OP.exe"; Description: "Launch Dub by OP"; Flags: nowait postinstall skipifsilent
"@
Set-Content -Path $IssPath -Value $IssContent -Encoding UTF8

$IsccExe = $null
$IsccCmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if ($IsccCmd) {
    $IsccExe = $IsccCmd.Source
} else {
    foreach ($cand in @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )) {
        if (Test-Path $cand) {
            $IsccExe = $cand
            break
        }
    }
}

if ($IsccExe) {
    Write-Host "Compiling Windows installer with Inno Setup ($IsccExe)..." -ForegroundColor Cyan
    & $IsccExe $IssPath
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed!" }
    Write-Host "Installer created in $RepoRoot\dist" -ForegroundColor Green
} else {
    Write-Host "Inno Setup (ISCC.exe) not installed. Generated script at $IssPath." -ForegroundColor Yellow
    Write-Host "Install Inno Setup 6 and run: ISCC.exe `"$IssPath`"" -ForegroundColor Yellow
}
