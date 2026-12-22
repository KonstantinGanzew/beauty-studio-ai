[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$dataRoot = if ($env:BEAUTY_STUDIO_DATA) { $env:BEAUTY_STUDIO_DATA } else { Join-Path $env:LOCALAPPDATA 'BeautyStudioAI' }
$file = Join-Path $dataRoot 'connection.json'
if (-not (Test-Path -LiteralPath $file)) { Write-Host 'Service is not running.'; return }
$connection = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$($connection.port)/v1/shutdown" -Headers @{Authorization="Bearer $($connection.token)"} | Out-Null
Write-Host 'Shutdown requested. Active AI processing will be cancelled and its worker stopped.'
