param(
    [ValidateSet('up', 'build', 'start', 'stop', 'restart', 'status', 'graph', 'simulate', 'forecast', 'identify', 'fit', 'learn', 'audit', 'package', 'blank', 'tutorial', 'project-init', 'readiness', 'log', 'race-check', 'race-up', 'race-arm', 'race-disarm', 'sils-check', 'sils-up', 'sils-start', 'sils-pause', 'sils-reset')]
    [string]$Action = 'up',
    [ValidateSet('sim', 'measure', 'live', 'live_wifi', 'live_wifi_sils')]
    [string]$Mode = 'sim',
    [string]$Profile = 'config/solar/bwsc_2027_demo.yaml',
    [string]$Distro = '',
    [ValidateSet('init', 'step', 'run-all', 'status', 'reset')]
    [string]$TutorialAction = 'status',
    [ValidateSet('inventory', 'identify', 'weather', 'plan', 'simulate', 'preflight', 'live-dry-run')]
    [string]$TutorialStep = 'inventory',
    [string]$ProjectName = '',
    [string]$VehicleId = '',
    [ValidateSet('bwsc2027_template', 'other_template')]
    [string]$ProjectTemplate = 'bwsc2027_template',
    [string]$ProjectOutputRoot = '',
    [string]$EventName = '',
    [string]$ProjectTimezone = 'Australia/Darwin',
    [string]$EventStartUtc = '2027-01-01T00:00:00Z',
    [double]$RaceKm = 3035.5,
    [ValidateSet('all', 'known', 'identify', 'plan', 'race', 'sils')]
    [string]$ReadinessPhase = 'all'
)

$ErrorActionPreference = 'Stop'

function Normalize-WslText {
    param([string]$Text)
    if ($null -eq $Text) {
        return ''
    }
    return ([string]$Text).Replace("`0", '').Trim()
}

function Resolve-WslDistro {
    param([string]$Preferred)
    if ($Preferred) {
        return (Normalize-WslText $Preferred)
    }
    $installed = (& wsl.exe -l -q) | ForEach-Object { Normalize-WslText $_ } | Where-Object { $_ }
    foreach ($candidate in @('Ubuntu-22.04', 'Ubuntu', 'Ubuntu-24.04')) {
        if ($installed -contains $candidate) {
            return $candidate
        }
    }
    if ($installed.Count -gt 0) {
        return $installed[0]
    }
    throw 'WSL distro was not found.'
}

function Resolve-WslArgPath {
    param(
        [string]$TargetDistro,
        [string]$PathValue
    )
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        return ''
    }
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        $portablePath = $PathValue -replace '\\', '/'
        return (& wsl.exe -d $TargetDistro wslpath -a $portablePath).Trim()
    }
    return ($PathValue -replace '\\', '/')
}

function Invoke-WslRepoCommand {
    param(
        [string]$RepoRoot,
        [string]$TargetDistro,
        [string]$Command,
        [string]$TargetMode,
        [string]$ProfilePath
    )
    $portableRepoRoot = $RepoRoot -replace '\\', '/'
    $wslRepo = (& wsl.exe -d $TargetDistro wslpath -a $portableRepoRoot).Trim()
    if (-not $wslRepo) {
        throw 'Failed to resolve the workspace path in WSL.'
    }
    $wslProfile = Resolve-WslArgPath -TargetDistro $TargetDistro -PathValue $ProfilePath
    & wsl.exe -d $TargetDistro bash -lc "cd '$wslRepo' && bash './scripts/solar_control.sh' '$Command' '$TargetMode' '$wslProfile'"
}

function Wait-ForDashboard {
    param([int]$Port = 8080)
    $uris = @(
        "http://localhost:$Port/api/state",
        "http://127.0.0.1:$Port/api/state",
        "http://wsl.localhost:$Port/api/state"
    )
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline) {
        foreach ($uri in $uris) {
            try {
                $res = Invoke-RestMethod -Uri $uri -Method Get -TimeoutSec 2
                if ($null -ne $res.ts) {
                    return $uri
                }
            } catch {
            }
        }
        Start-Sleep -Milliseconds 750
    }
    return $null
}

function Get-ProfileDashboardPort {
    param([string]$ProfilePath)
    $resolved = Join-Path $repoRoot $ProfilePath
    if (-not (Test-Path $resolved)) {
        return 8080
    }
    $inRuntime = $false
    foreach ($line in Get-Content $resolved) {
        if ($line -match '^\s*runtime\s*:\s*$') {
            $inRuntime = $true
            continue
        }
        if ($inRuntime -and $line -match '^\S') {
            break
        }
        if ($inRuntime -and $line -match '^\s*dashboard_port\s*:\s*([0-9]+)\s*$') {
            return [int]$Matches[1]
        }
    }
    return 8080
}

function Get-ProfileSimulationReportPath {
    param([string]$ProfilePath)
    $resolved = Join-Path $repoRoot $ProfilePath
    $outputDir = 'outputs/prerace'
    $outputPrefix = 'solar_prerace'
    $reportHtml = ''
    $latestManifest = ''
    if (-not (Test-Path $resolved)) {
        return (Join-Path $repoRoot (Join-Path $outputDir "$outputPrefix`_report.html"))
    }
    $inSimulation = $false
    foreach ($line in Get-Content $resolved) {
        if ($line -match '^\s*simulation\s*:\s*$') {
            $inSimulation = $true
            continue
        }
        if ($inSimulation -and $line -match '^\S') {
            break
        }
        if (-not $inSimulation) {
            continue
        }
        if ($line -match '^\s*output_dir\s*:\s*(.+?)\s*$') {
            $outputDir = $Matches[1].Trim().Trim("'`"")
            continue
        }
        if ($line -match '^\s*output_prefix\s*:\s*(.+?)\s*$') {
            $outputPrefix = $Matches[1].Trim().Trim("'`"")
            continue
        }
        if ($line -match '^\s*report_html\s*:\s*(.+?)\s*$') {
            $reportHtml = $Matches[1].Trim().Trim("'`"")
            continue
        }
        if ($line -match '^\s*latest_manifest_json\s*:\s*(.+?)\s*$') {
            $latestManifest = $Matches[1].Trim().Trim("'`"")
        }
    }
    if ([string]::IsNullOrWhiteSpace($latestManifest)) {
        $latestManifest = Join-Path $outputDir 'latest_simulation_run.json'
    }
    if (-not [System.IO.Path]::IsPathRooted($latestManifest)) {
        $latestManifest = Join-Path $repoRoot $latestManifest
    }
    if (Test-Path $latestManifest) {
        try {
            $manifest = Get-Content $latestManifest -Raw | ConvertFrom-Json
            if ($null -ne $manifest.report_html -and -not [string]::IsNullOrWhiteSpace([string]$manifest.report_html)) {
                $candidate = [string]$manifest.report_html
                if (-not [System.IO.Path]::IsPathRooted($candidate)) {
                    $candidate = Join-Path $repoRoot $candidate
                }
                return $candidate
            }
        } catch {
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($reportHtml)) {
        if ([System.IO.Path]::IsPathRooted($reportHtml)) {
            return $reportHtml
        }
        return (Join-Path $repoRoot $reportHtml)
    }
    return (Join-Path $repoRoot (Join-Path $outputDir "$outputPrefix`_report.html"))
}

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($Action -eq 'project-init') {
    if ([string]::IsNullOrWhiteSpace($ProjectName)) {
        throw '-ProjectName is required for project-init.'
    }
    if ([string]::IsNullOrWhiteSpace($VehicleId)) {
        throw '-VehicleId is required for project-init.'
    }
    $projectArgs = @(
        'scripts/create_vehicle_project.py',
        '--project-name', $ProjectName,
        '--vehicle-id', $VehicleId,
        '--template', $ProjectTemplate,
        '--timezone', $ProjectTimezone,
        '--start-utc', $EventStartUtc,
        '--race-km', ([string]::Format([System.Globalization.CultureInfo]::InvariantCulture, '{0}', $RaceKm))
    )
    if (-not [string]::IsNullOrWhiteSpace($ProjectOutputRoot)) {
        $projectArgs += @('--output-root', $ProjectOutputRoot)
    }
    if (-not [string]::IsNullOrWhiteSpace($EventName)) {
        $projectArgs += @('--event-name', $EventName)
    }
    $exitCode = 0
    Push-Location $repoRoot
    try {
        & python @projectArgs
        $exitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    exit $exitCode
}

if ($Action -eq 'readiness') {
    $readinessArgs = @(
        'scripts/check_vehicle_project_readiness.py',
        '--profile', $Profile,
        '--phase', $ReadinessPhase
    )
    $exitCode = 0
    Push-Location $repoRoot
    try {
        & python @readinessArgs
        $exitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    exit $exitCode
}

if ($Action -in @('package', 'blank')) {
    $builder = if ($Action -eq 'package') { 'scripts/create_solarcar_only_package.py' } else { 'scripts/create_solarcar_blank_package.py' }
    Push-Location $repoRoot
    try {
        & python $builder --force
        if ($LASTEXITCODE -ne 0) {
            throw "$builder failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
    exit 0
}

if ($Action -eq 'tutorial') {
    Push-Location $repoRoot
    try {
        $tutorialArgs = @('scripts/tutorial_mode.py', $TutorialAction)
        if ($TutorialAction -eq 'step') {
            $tutorialArgs += $TutorialStep
        }
        & python @tutorialArgs
        if ($LASTEXITCODE -ne 0) {
            throw "tutorial failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
    exit 0
}

$resolvedDistro = Resolve-WslDistro -Preferred $Distro
$graphPath = Join-Path $repoRoot "rqt_graph_solar_$Mode.png"
$dashboardPort = Get-ProfileDashboardPort -ProfilePath $Profile

switch ($Action) {
    'up' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'up' -TargetMode $Mode -ProfilePath $Profile
        if ($Mode -in @('sim', 'measure', 'live', 'live_wifi', 'live_wifi_sils')) {
            $dashboardUri = Wait-ForDashboard -Port $dashboardPort
            if (-not $dashboardUri) {
                throw "Dashboard did not become available on port $dashboardPort."
            }
            Start-Process $dashboardUri | Out-Null
            Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'graph' -TargetMode $Mode -ProfilePath $Profile
            if (Test-Path $graphPath) {
                Start-Process $graphPath | Out-Null
            }
        }
    }
    'build' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'build' -TargetMode $Mode -ProfilePath $Profile
    }
    'start' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'start' -TargetMode $Mode -ProfilePath $Profile
    }
    'stop' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'stop' -TargetMode $Mode -ProfilePath $Profile
    }
    'restart' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'restart' -TargetMode $Mode -ProfilePath $Profile
    }
    'status' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'status' -TargetMode $Mode -ProfilePath $Profile
    }
    'graph' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'graph' -TargetMode $Mode -ProfilePath $Profile
        if (Test-Path $graphPath) {
            Start-Process $graphPath | Out-Null
        }
    }
    'simulate' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'simulate' -TargetMode 'sim' -ProfilePath $Profile
        $reportPath = Get-ProfileSimulationReportPath -ProfilePath $Profile
        if (Test-Path $reportPath) {
            Start-Process $reportPath | Out-Null
        }
    }
    'forecast' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'forecast' -TargetMode 'sim' -ProfilePath $Profile
    }
    'identify' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'identify' -TargetMode 'sim' -ProfilePath $Profile
    }
    'fit' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'fit' -TargetMode 'sim' -ProfilePath $Profile
    }
    'learn' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'learn' -TargetMode 'sim' -ProfilePath $Profile
    }
    'audit' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'audit' -TargetMode 'sim' -ProfilePath $Profile
    }
    'log' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'log' -TargetMode $Mode -ProfilePath $Profile
    }
    'race-check' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'race-check' -TargetMode 'live_wifi' -ProfilePath $Profile
    }
    'race-up' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'race-up' -TargetMode 'live_wifi' -ProfilePath $Profile
    }
    'race-arm' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'race-arm' -TargetMode 'live_wifi' -ProfilePath $Profile
    }
    'race-disarm' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'race-disarm' -TargetMode 'live_wifi' -ProfilePath $Profile
    }
    'sils-check' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'sils-check' -TargetMode 'live_wifi_sils' -ProfilePath $Profile
    }
    'sils-up' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'sils-up' -TargetMode 'live_wifi_sils' -ProfilePath $Profile
        $dashboardUri = Wait-ForDashboard -Port $dashboardPort
        if (-not $dashboardUri) {
            throw "SILS dashboard did not become available on port $dashboardPort."
        }
        Start-Process $dashboardUri | Out-Null
    }
    'sils-start' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'sils-start' -TargetMode 'live_wifi_sils' -ProfilePath $Profile
    }
    'sils-pause' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'sils-pause' -TargetMode 'live_wifi_sils' -ProfilePath $Profile
    }
    'sils-reset' {
        Invoke-WslRepoCommand -RepoRoot $repoRoot -TargetDistro $resolvedDistro -Command 'sils-reset' -TargetMode 'live_wifi_sils' -ProfilePath $Profile
    }
}
