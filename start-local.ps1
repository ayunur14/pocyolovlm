param([switch]$Restart)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Restart) { & (Join-Path $PSScriptRoot 'stop-local.ps1') }
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $pythonExe)) {
    $pythonExe = Join-Path $PSScriptRoot 'test\Scripts\python.exe'
}
$nodeExe = (Get-Command node.exe).Source
$runtimeDir = Join-Path $PSScriptRoot '.runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
if (!(Test-Path -LiteralPath $pythonExe)) { throw 'Create .venv or test and install backend/requirements.txt first.' }
if (!(Test-Path -LiteralPath 'dist\index.html')) { throw 'Run npm.cmd run build first.' }
$services = @(
    @{ Name = 'yolo'; Port = 8000; Health = 'http://127.0.0.1:8000/health'; Exe = $pythonExe; Args = '-u backend/service.py yolo' },
    @{ Name = 'vlm'; Port = 8001; Health = 'http://127.0.0.1:8001/health'; Exe = $pythonExe; Args = '-u backend/service.py vlm' },
    @{ Name = 'web'; Port = 3000; Health = 'http://127.0.0.1:3000/api/health'; Exe = $nodeExe; Args = 'node_modules/tsx/dist/cli.mjs server.ts' }
)
$env:NODE_ENV = 'production'
foreach ($service in $services) {
    try {
        $existingHealth = Invoke-RestMethod -Uri $service.Health -TimeoutSec 2
        if ($existingHealth.status -eq 'ok') {
            Write-Host "$($service.Name) already running on port $($service.Port)."
            continue
        }
    } catch { }
    $pidFile = Join-Path $runtimeDir "$($service.Name).pid"
    if (Test-Path -LiteralPath $pidFile) {
        $recordedId = [int](Get-Content -LiteralPath $pidFile)
        $recordedProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $recordedId"
        $marker = if ($service.Name -eq 'web') { 'node_modules/tsx/dist/cli.mjs server.ts' } else { "backend/service.py $($service.Name)" }
        if ($recordedProcess -and $recordedProcess.CommandLine -like "*$marker*") {
            Write-Host "$($service.Name) is still starting; waiting for readiness."
            continue
        }
    }
    if (Get-NetTCPConnection -LocalPort $service.Port -State Listen -ErrorAction SilentlyContinue) {
        Write-Host "Port $($service.Port) already listening; checking health."
        continue
    }
    $process = Start-Process -FilePath $service.Exe -ArgumentList $service.Args -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtimeDir "$($service.Name).out.log") -RedirectStandardError (Join-Path $runtimeDir "$($service.Name).err.log")
    $process.Id | Set-Content -LiteralPath (Join-Path $runtimeDir "$($service.Name).pid")
}
$deadline = (Get-Date).AddSeconds(90)
do {
    $allReady = $true
    foreach ($service in $services) {
        try {
            $health = Invoke-RestMethod -Uri $service.Health -TimeoutSec 2
            if ($health.status -ne 'ok') { $allReady = $false }
        } catch { $allReady = $false }
    }
    if ($allReady) { break }
    Start-Sleep -Seconds 1
} while ((Get-Date) -lt $deadline)
if (!$allReady) { throw 'Startup failed. Check .runtime\*.err.log.' }
Write-Host 'Ready: http://127.0.0.1:3000 - choose Load Video or Image Upload to test detection.'
