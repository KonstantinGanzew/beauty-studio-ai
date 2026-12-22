[CmdletBinding()]
param([ValidateSet('auto','cpu')][string]$Device = 'auto')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$dataRoot = if ($env:BEAUTY_STUDIO_DATA) { $env:BEAUTY_STUDIO_DATA } else { Join-Path $env:LOCALAPPDATA 'BeautyStudioAI' }
$connectionFile = Join-Path $dataRoot 'connection.json'
function Get-ServiceHealth {
    try {
        $connection = Get-Content -LiteralPath $connectionFile -Raw | ConvertFrom-Json
        return Invoke-RestMethod -Uri "http://127.0.0.1:$($connection.port)/v1/health" -Headers @{Authorization="Bearer $($connection.token)"} -TimeoutSec 2
    } catch { return $null }
}
if (Get-ServiceHealth) { Write-Host 'BEAUTY STUDIO AI is already running.'; return }
$pythonExe = Join-Path $projectRoot '.runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run scripts\Setup.ps1 first.' }
New-Item -ItemType Directory -Force -Path $dataRoot | Out-Null
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Start-Process -FilePath $pythonExe -ArgumentList @('-m','beautystudio','serve','--device',$Device) -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $dataRoot 'service.stdout.log') -RedirectStandardError (Join-Path $dataRoot 'service.log') | Out-Null
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    Start-Sleep -Milliseconds 500
    if (Get-ServiceHealth) { Write-Host 'BEAUTY STUDIO AI local service is ready.'; return }
}
throw "Service did not start. See $dataRoot\service.log"
