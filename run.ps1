<#
.SYNOPSIS
    Manage the neural network experiment environment (Windows PowerShell).

.DESCRIPTION
    Three operational modes:

        setup   – Create a virtual environment and install dependencies.
        start   – Run the full experiment sweep (main.py).
        analyze – Generate plots from the latest results CSV (analyzer.py).

.PARAMETER Mode
    One of: setup | start | analyze  (default: start)

.EXAMPLE
    .\run.ps1 setup
    .\run.ps1 start
    .\run.ps1 analyze
#>

param(
    [ValidateSet("setup", "start", "analyze")]
    [string]$Mode = "start"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function Write-Info  ([string]$Msg) { Write-Host $Msg -ForegroundColor Cyan    }
function Write-Ok    ([string]$Msg) { Write-Host $Msg -ForegroundColor Green   }
function Write-Warn  ([string]$Msg) { Write-Host $Msg -ForegroundColor Yellow  }
function Write-Err   ([string]$Msg) { Write-Host $Msg -ForegroundColor Red     }

function Assert-Venv {
    if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
        Write-Err "Virtual environment not found."
        Write-Warn "Run first:  .\run.ps1 setup"
        exit 1
    }
}

# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

switch ($Mode) {

    "setup" {
        Write-Info "Creating virtual environment…"
        if (-not (Test-Path ".\.venv")) {
            python -m venv .venv
        } else {
            Write-Warn ".venv already exists – skipping creation."
        }

        Write-Info "Installing dependencies from requirements.txt…"
        & .\.venv\Scripts\pip install --upgrade pip
        & .\.venv\Scripts\pip install -r requirements.txt

        Write-Ok "Setup complete."
        Write-Info "Activate manually with:  .\.venv\Scripts\Activate.ps1"
    }

    "start" {
        Assert-Venv
        Write-Info "Starting experiment sweep…"
        & .\.venv\Scripts\python main.py
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Experiment exited with code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
        Write-Ok "Experiment complete."
    }

    "analyze" {
        Assert-Venv
        Write-Info "Running analyzer…"
        & .\.venv\Scripts\python analyzer.py
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Analyzer exited with code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
        Write-Ok "Analysis complete."
    }
}
