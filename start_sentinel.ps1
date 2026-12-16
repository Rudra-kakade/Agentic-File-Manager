$BaseDir = $PSScriptRoot

Write-Host "  =======================================" -ForegroundColor DarkYellow
Write-Host "  |        SentinelAI  -  Starting      |" -ForegroundColor DarkYellow
Write-Host "  =======================================" -ForegroundColor DarkYellow
Write-Host ""

# -- Load environment -----------------------------------------------------
$envFile = "C:\ProgramData\SentinelAI\config\sentinel.env"
if (Test-Path $envFile) {
    Write-Host "[config] Loading environment from $envFile" -ForegroundColor DarkGray
    Get-Content $envFile | Where-Object { $_ -match '^([^#=]+)=(.*)$' } | ForEach-Object {
        # Use PowerShell $env: provider so child processes inherit the vars
        Set-Item -Path "env:$($Matches[1].Trim())" -Value $Matches[2].Trim()
    }
}

# User-writable watch_paths.json overrides read-only ProgramData sentinel.env
$userWatchJson = Join-Path $env:LOCALAPPDATA "SentinelAI\config\watch_paths.json"
if (Test-Path $userWatchJson) {
    try {
        $parsedWatch = Get-Content $userWatchJson -Raw | ConvertFrom-Json
        if ($parsedWatch.watch_paths -and $parsedWatch.watch_paths.Count -gt 0) {
            $env:SENTINEL_WATCH_PATHS = ($parsedWatch.watch_paths -join ";")
            Write-Host "[config] Loaded user watch paths: $($env:SENTINEL_WATCH_PATHS)" -ForegroundColor DarkGray
        }
    } catch {
        Write-Host "[config] Warning: could not parse $userWatchJson" -ForegroundColor Yellow
    }
}

# -- Kill stale processes -------------------------------------------------
Write-Host "[cleanup] Stopping any stale SentinelAI processes..." -ForegroundColor DarkGray

# Kill by name (fast path)
foreach ($proc in @("sentinel_daemon", "pythonw", "python")) {
    Get-Process -Name $proc -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
# Stop any hidden system-tray SentinelAI Electron instance from this workspace
Get-Process -Name "electron" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -and $_.Path.StartsWith($BaseDir, [System.StringComparison]::OrdinalIgnoreCase)
} | Stop-Process -Force -ErrorAction SilentlyContinue

# Belt-and-suspenders: kill any process still holding ports 19410-19414
foreach ($port in 19410..19414) {
    $conn = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($conn) {
        $conn | ForEach-Object {
            Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}

# Short pause so the OS releases port bindings before we try to reuse them
Start-Sleep -Milliseconds 800

# -- Helper: wait for a TCP port to become reachable ----------------------
function Wait-ForPort {
    param(
        [string]$Host_ = "127.0.0.1",
        [int]$Port,
        [string]$ServiceName,
        [int]$TimeoutSeconds = 30
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $tcp = New-Object System.Net.Sockets.TcpClient
            $tcp.Connect($Host_, $Port)
            $tcp.Close()
            Write-Host "  [OK] $ServiceName is listening on port $Port" -ForegroundColor Green
            return $true
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    Write-Host "  [FAIL] $ServiceName did not respond on port $Port within ${TimeoutSeconds}s" -ForegroundColor Red
    return $false
}

# -- Log directory (defined BEFORE starting services so all stderr logs work) --
$logDir = "C:\ProgramData\SentinelAI\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# -- 1. Python Vector Store (port 19412) -----------------------------------
$embeddingPython = Join-Path $BaseDir "embedding\venv\Scripts\pythonw.exe"
if (Test-Path $embeddingPython) {
    Write-Host "[vstore] Starting Vector Store..." -ForegroundColor White
    Start-Process -FilePath $embeddingPython `
        -ArgumentList "-m vector_store" `
        -WorkingDirectory (Join-Path $BaseDir "embedding") `
        -RedirectStandardError "$logDir\vector_store.err.log" `
        -WindowStyle Hidden
    Wait-ForPort -Port 19412 -ServiceName "sentinel-vectorstore" -TimeoutSeconds 20 | Out-Null
} else {
    Write-Host "[vstore] Python venv not found at $embeddingPython" -ForegroundColor Yellow
}

# -- 2. Python Embedding Engine (port 19411) -------------------------------
if (Test-Path $embeddingPython) {
    Write-Host "[embed]  Starting Embedding Engine..." -ForegroundColor White
    Start-Process -FilePath $embeddingPython `
        -ArgumentList "-m engine" `
        -WorkingDirectory (Join-Path $BaseDir "embedding") `
        -RedirectStandardError "$logDir\embed.err.log" `
        -WindowStyle Hidden
    Wait-ForPort -Port 19411 -ServiceName "sentinel-embedding" -TimeoutSeconds 25 | Out-Null
} else {
    Write-Host "[embed]  Python venv not found at $embeddingPython" -ForegroundColor Yellow
}

# -- 3. Rust Daemon (port 19410) -------------------------------------------
$daemonPath = Join-Path $BaseDir "DAEMON\sentinel_daemon\target\release\sentinel_daemon.exe"

if (-not (Test-Path $daemonPath)) {
    Write-Host "[daemon] Binary not found. Building daemon for Windows..." -ForegroundColor Yellow
    $cargoToml = Join-Path $BaseDir "DAEMON\sentinel_daemon\Cargo.toml"
    if (Test-Path $cargoToml) {
        Push-Location (Join-Path $BaseDir "DAEMON\sentinel_daemon")
        & cargo build --release 2>&1 | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
        $buildResult = $LASTEXITCODE
        Pop-Location
        if ($buildResult -ne 0) {
            Write-Host "[daemon] Build FAILED (exit code $buildResult)" -ForegroundColor Red
        } else {
            Write-Host "[daemon] Build successful!" -ForegroundColor Green
        }
    }
}

if (Test-Path $daemonPath) {
    Write-Host "[daemon] Starting Rust Daemon..." -ForegroundColor White
    Start-Process -FilePath $daemonPath -WindowStyle Hidden `
        -RedirectStandardOutput "$logDir\daemon.out.log" `
        -RedirectStandardError "$logDir\daemon.err.log" | Out-Null
    Wait-ForPort -Port 19410 -ServiceName "sentinel-daemon" -TimeoutSeconds 15 | Out-Null
} else {
    Write-Host "[daemon] Skipping - binary not available" -ForegroundColor Yellow
}

# -- 4. Python Query Engine (port 19414) -----------------------------------
$queryPython = Join-Path $BaseDir "QUERY\venv\Scripts\pythonw.exe"
if (Test-Path $queryPython) {
    Write-Host "[query]  Starting Query Engine..." -ForegroundColor White
    Start-Process -FilePath $queryPython `
        -ArgumentList "-m LLM.server --socket-address 127.0.0.1:19414" `
        -WorkingDirectory (Join-Path $BaseDir "QUERY") `
        -RedirectStandardError "$logDir\query.err.log" `
        -WindowStyle Hidden
} else {
    Write-Host "[query]  Python venv not found at $queryPython" -ForegroundColor Yellow
}

# -- 5. Python Orchestrator (port 19413) -----------------------------------
if (Test-Path $queryPython) {
    Write-Host "[orch]   Starting Orchestrator..." -ForegroundColor White
    $orchAddr = if ($env:SENTINEL_ORCHESTRATOR_ADDRESS) { $env:SENTINEL_ORCHESTRATOR_ADDRESS } else { "127.0.0.1:19413" }
    Start-Process -FilePath $queryPython `
        -ArgumentList "-m Orchestrator.orchestrator_server --socket-address $orchAddr" `
        -WorkingDirectory (Join-Path $BaseDir "QUERY") `
        -RedirectStandardError "$logDir\orchestrator.err.log" `
        -WindowStyle Hidden
    $orchOk = Wait-ForPort -Port 19413 -ServiceName "sentinel-orchestrator" -TimeoutSeconds 20
    if (-not $orchOk) {
        Write-Host "  [hint] Check log: $logDir\orchestrator.err.log" -ForegroundColor DarkGray
    }
} else {
    Write-Host "[orch]   Python venv not found" -ForegroundColor Yellow
}

# -- 6. Electron UI -------------------------------------------------------
Write-Host ""
Write-Host "[ui]     Starting Electron UI..." -ForegroundColor Cyan
# Clear ELECTRON_RUN_AS_NODE in case launched from an Electron-based IDE terminal (VS Code / Antigravity)
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
$uiDir = Join-Path $BaseDir "UI\interface"
if (Test-Path $uiDir) {
    Push-Location $uiDir
    if (-not (Test-Path "node_modules")) {
        Write-Host "[ui]     Installing UI dependencies (npm install)..." -ForegroundColor Gray
        npm install
    }
    Write-Host "[ui]     Launching..." -ForegroundColor Green
    npm start
    Pop-Location
} else {
    Write-Host "[ui]     UI directory not found at $uiDir" -ForegroundColor Red
}

Write-Host ""
Write-Host "  All services launched. Check minimized windows for logs." -ForegroundColor Green
Write-Host ""

