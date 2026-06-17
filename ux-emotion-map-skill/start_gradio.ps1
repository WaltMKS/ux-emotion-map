$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

$venv = Join-Path $root ".venv"
$python = Join-Path $venv "Scripts\python.exe"
$knownPython = Join-Path $env:USERPROFILE ".pyenv\pyenv-win\versions\3.11.9\python.exe"

Write-Host "[UX Emotion Map Skill] Working directory:"
Write-Host $root
Write-Host ""

function Invoke-BasePythonVenv {
    param([string]$TargetVenv)

    if (Test-Path -LiteralPath $knownPython) {
        Write-Host "[Setup] Base Python: $knownPython"
        & $knownPython -m venv $TargetVenv
        return
    }

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($version in @("-3.11", "-3.10", "-3.12")) {
            & py $version -c "import sys; raise SystemExit(0 if sys.version_info[:2] in [(3,10),(3,11),(3,12)] else 1)" *> $null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "[Setup] Base Python: py $version"
                & py $version -m venv $TargetVenv
                return
            }
        }
    }

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        Write-Host "[Setup] Base Python: $($pythonCmd.Source)"
        & $pythonCmd.Source -m venv $TargetVenv
        return
    }

    throw "Python was not found. Please install Python 3.10, 3.11, or 3.12."
}

if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "[Setup] Creating local virtual environment..."
    Invoke-BasePythonVenv -TargetVenv $venv
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Failed to create .venv."
}

$versionText = & $python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($versionText -notin @("3.10", "3.11", "3.12")) {
    Write-Host "[Setup] Existing .venv uses Python $versionText, recreating with a compatible Python..."
    Remove-Item -LiteralPath $venv -Recurse -Force
    Invoke-BasePythonVenv -TargetVenv $venv
    if (-not (Test-Path -LiteralPath $python)) {
        throw "Failed to recreate .venv with a compatible Python."
    }
}

Write-Host "[Check] Checking Python dependencies..."
$oldErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $python -c "import gradio, cv2, onnxruntime, torch, librosa, pandas, matplotlib" *> $null
$depsOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $oldErrorActionPreference

if (-not $depsOk) {
    Write-Host "[Setup] Installing requirements. First run may take several minutes..."
    & $python -m pip install -r requirements.txt -i https://pypi.org/simple --timeout 180 --retries 3
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Check the network and retry."
    }
}

function Test-GradioUrl {
    param([string]$TargetUrl)
    try {
        Invoke-WebRequest -Uri $TargetUrl -UseBasicParsing -TimeoutSec 2 *> $null
        return $true
    } catch {
        return $false
    }
}

function Get-PortOwner {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $conn) {
        return $null
    }
    try {
        return Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)"
    } catch {
        return $null
    }
}

$port = 7860
while ($true) {
    $owner = Get-PortOwner -Port $port
    if ($null -eq $owner) {
        break
    }

    $url = "http://127.0.0.1:$port"
    if (Test-GradioUrl -TargetUrl $url) {
        Write-Host "[Start] Existing Gradio page is already running at $url"
        Start-Process $url
        return
    }

    Write-Host "[Start] Port $port is busy (PID $($owner.ProcessId)); trying next port..."
    $port += 1
    if ($port -gt 7870) {
        throw "No free port found between 7860 and 7870."
    }
}

$url = "http://127.0.0.1:$port"
Write-Host "[Start] Gradio will open at $url"

Start-Job -ArgumentList $url -ScriptBlock {
    param([string]$TargetUrl)
    for ($i = 0; $i -lt 60; $i++) {
        try {
            Invoke-WebRequest -Uri $TargetUrl -UseBasicParsing -TimeoutSec 2 *> $null
            Start-Process $TargetUrl
            return
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    Start-Process $TargetUrl
} | Out-Null

$env:UX_EMOTION_MAP_PORT = "$port"
& $python app.py --server-port $port
