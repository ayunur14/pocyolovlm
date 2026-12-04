$ErrorActionPreference = 'Stop'
foreach ($name in @('web', 'vlm', 'yolo')) {
    $pidFile = Join-Path $PSScriptRoot ".runtime\$name.pid"
    if (!(Test-Path -LiteralPath $pidFile)) { continue }
    $servicePid = [int](Get-Content -LiteralPath $pidFile)
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $servicePid"
    if (!$process) { continue }
    # Only stop the process trees recorded by this project's launcher.
    $marker = if ($name -eq 'web') { 'node_modules/tsx/dist/cli.mjs server.ts' } else { "backend/service.py $name" }
    if ($process.CommandLine -notlike "*$marker*") { throw "PID $servicePid was reused; refusing to stop it." }
    function Stop-ServiceTree([int]$parentId) {
        # Windows closes the console host when its application exits.
        Get-CimInstance Win32_Process -Filter "ParentProcessId = $parentId" |
            Where-Object { $_.Name -ne 'conhost.exe' } |
            ForEach-Object { Stop-ServiceTree $_.ProcessId }
        $running = Get-Process -Id $parentId -ErrorAction SilentlyContinue
        if ($running) {
            try { $running.Kill() }
            catch { if (Get-Process -Id $parentId -ErrorAction SilentlyContinue) { throw } }
        }
    }
    Stop-ServiceTree $servicePid
    Write-Host "Stopped $name"
}
