param(
    [ValidateSet('init', 'step', 'run-all', 'status', 'reset')]
    [string]$Action = 'status',
    [ValidateSet('inventory', 'identify', 'weather', 'plan', 'simulate', 'preflight', 'live-dry-run')]
    [string]$Step = 'inventory'
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = '1'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$arguments = @('scripts/tutorial_mode.py', $Action)
if ($Action -eq 'step') {
    $arguments += $Step
}

Push-Location $repoRoot
try {
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "tutorial failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}
