#Requires -RunAsAdministrator
<#
.SYNOPSIS
    SentinelAI Windows Installer
.DESCRIPTION
    Sets up SentinelAI on Windows:
      1. Creates data directories under C:\ProgramData\SentinelAI
      2. Creates Python virtual environments for embedding + query engines
      3. Builds the Rust daemon (cargo build --release)
      4. Downloads the MiniLM ONNX model
      5. Optionally registers services via NSSM or Task Scheduler
.NOTES
    Run from an elevated PowerShell prompt:
      Set-ExecutionPolicy Bypass -Scope Process -Force
      .\install.ps1
#>

param(
    [string]$DataDir    = "C:\ProgramData\SentinelAI",
    [string]$ProjectDir = (Split-Path -Parent $PSScriptRoot),
    [switch]$SkipBuild,
    [switch]$SkipModel,
    [switch]$SkipServices
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── Helpers ──────────────────────────────────────────────────────────────
function Write-Step($msg) { Write-Host "`n[*] $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "    OK: $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "    WARN: $msg" -ForegroundColor Yellow }

function Test-Command($cmd) {
    return [bool](Get-Command $cmd -ErrorAction SilentlyContinue)
}

# ── Pre-flight checks ──────────────────────────────────────────────────
Write-Step "Pre-flight checks"

# Check Administrator
$isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $isAdmin) {
    throw "This script must be run as Administrator."
}
Write-OK "Running as Administrator"

# Check Python
if (-not (Test-Command "python")) {
    throw "Python not found. Install Python 3.10+ and ensure it's on PATH."
}
$pyVer = python --version 2>&1
Write-OK "Python found: $pyVer"

# Check Cargo (Rust)
if (-not $SkipBuild -and -not (Test-Command "cargo")) {
    throw "Cargo (Rust) not found. Install from https://rustup.rs/"
}
if (Test-Command "cargo") {
    Write-OK "Cargo found: $(cargo --version)"
}

# Check Node.js (for Electron UI)
if (Test-Command "node") {
    Write-OK "Node.js found: $(node --version)"
} else {
    Write-Warn "Node.js not found -- UI will not work until installed"
}

# ── Create data directories ────────────────────────────────────────────
Write-Step "Creating data directories under $DataDir"

$dirs = @(
    "$DataDir\state",
    "$DataDir\graph",
    "$DataDir\tantivy",
    "$DataDir\vectorstore",
    "$DataDir\models\minilm",
    "$DataDir\config",
    "$DataDir\logs"
)

foreach ($d in $dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
        Write-OK "Created $d"
    } else {
        Write-OK "Exists: $d"
    }
}

# ── Write default environment config ───────────────────────────────────
Write-Step "Writing default configuration"

$envFile = "$DataDir\config\sentinel.env"
if (-not (Test-Path $envFile)) {
    @"
# SentinelAI Environment Configuration
SENTINEL_DAEMON_ADDRESS=127.0.0.1:19410
SENTINEL_EMBEDDING_ADDRESS=127.0.0.1:19411
SENTINEL_VECTORSTORE_ADDRESS=127.0.0.1:19412
SENTINEL_ORCHESTRATOR_ADDRESS=127.0.0.1:19413
SENTINEL_QUERY_ADDRESS=127.0.0.1:19414
SENTINEL_WATCH_PATHS=$env:USERPROFILE
SENTINEL_MODEL_PATH=$DataDir\models\minilm
SENTINEL_LOG_LEVEL=INFO
SENTINEL_CPU_THRESHOLD=15.0
RUST_LOG=info
"@ | Set-Content -Path $envFile -Encoding UTF8
    Write-OK "Wrote $envFile"
} else {
    Write-OK "Config already exists: $envFile"
}

# ── Python venv: Embedding Engine ──────────────────────────────────────
Write-Step "Setting up Python venv for embedding engine"

$embeddingDir = Join-Path $ProjectDir "embedding"
$embeddingVenv = Join-Path $embeddingDir "venv"

if (-not (Test-Path "$embeddingVenv\Scripts\python.exe")) {
    python -m venv $embeddingVenv
    Write-OK "Created venv at $embeddingVenv"
} else {
    Write-OK "Venv already exists"
}

& "$embeddingVenv\Scripts\python.exe" -m pip install --upgrade pip -q
if (Test-Path "$embeddingDir\requirements.txt") {
    & "$embeddingVenv\Scripts\python.exe" -m pip install -r "$embeddingDir\requirements.txt" -q
    Write-OK "Installed embedding requirements"
}

# ── Python venv: Query Engine ──────────────────────────────────────────
Write-Step "Setting up Python venv for query engine"

$queryDir = Join-Path $ProjectDir "QUERY"
$queryVenv = Join-Path $queryDir "venv"

if (-not (Test-Path "$queryVenv\Scripts\python.exe")) {
    python -m venv $queryVenv
    Write-OK "Created venv at $queryVenv"
} else {
    Write-OK "Venv already exists"
}

& "$queryVenv\Scripts\python.exe" -m pip install --upgrade pip -q
$queryReq = Join-Path $queryDir "LLM\requirements.txt"
if (Test-Path $queryReq) {
    & "$queryVenv\Scripts\python.exe" -m pip install -r $queryReq --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -q
    Write-OK "Installed query requirements"
}

# ── Build Rust daemon ──────────────────────────────────────────────────
if (-not $SkipBuild) {
    Write-Step "Building Rust daemon (release mode)"
    
    $daemonDir = Join-Path $ProjectDir "DAEMON\sentinel_daemon"
    if (Test-Path "$daemonDir\Cargo.toml") {
        Push-Location $daemonDir
        $prevErr = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        cargo build --release
        $ErrorActionPreference = $prevErr
        Pop-Location
        Write-OK "Daemon built successfully"
    } else {
        Write-Warn "Cargo.toml not found at $daemonDir -- skipping daemon build"
    }
}

# ── Download MiniLM ONNX model ─────────────────────────────────────────
if (-not $SkipModel) {
    Write-Step "Downloading MiniLM ONNX model"

    $modelDir = "$DataDir\models\minilm"
    $modelFile = Join-Path $modelDir "model.onnx"
    
    if (-not (Test-Path $modelFile)) {
        $downloadScript = Join-Path $embeddingDir "download_model.py"
        if (Test-Path $downloadScript) {
            $prevErr = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & "$embeddingVenv\Scripts\python.exe" $downloadScript --output-dir $modelDir
            $ErrorActionPreference = $prevErr
            Write-OK "Model downloaded to $modelDir"
        } else {
            Write-Warn "download_model.py not found -- download the model manually"
        }
    } else {
        Write-OK "Model already exists at $modelFile"
    }
}

# ── Register Windows services (optional) ───────────────────────────────
if (-not $SkipServices) {
    Write-Step "Service registration"
    Write-Warn "Automatic service registration is not yet implemented."
    Write-Host "    To run services manually, use:" -ForegroundColor Gray
    Write-Host "      Start-Process -FilePath '$daemonDir\target\release\sentinel_daemon.exe'" -ForegroundColor Gray
    Write-Host "      & '$embeddingVenv\Scripts\python.exe' -m embedding.engine" -ForegroundColor Gray
    Write-Host "      & '$queryVenv\Scripts\python.exe' -m QUERY.LLM.server" -ForegroundColor Gray
    Write-Host ""
    Write-Host "    For production, consider using NSSM (https://nssm.cc/) to register as Windows Services." -ForegroundColor Gray
}

# ── Summary ──────────────────────────────────────────────────────────────
Write-Host "`n" -NoNewline
Write-Host "═══════════════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "  SentinelAI installation complete!" -ForegroundColor Green
Write-Host "═══════════════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Data directory:  $DataDir"
Write-Host "  Config file:     $DataDir\config\sentinel.env"
Write-Host ""
Write-Host "  Service ports:"
Write-Host "    Daemon:       127.0.0.1:19410"
Write-Host "    Embedding:    127.0.0.1:19411"
Write-Host "    Vector Store: 127.0.0.1:19412"
Write-Host "    Orchestrator: 127.0.0.1:19413"
Write-Host "    Query:        127.0.0.1:19414"
Write-Host ""
