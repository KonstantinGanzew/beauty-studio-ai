[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'Start-Service.ps1')
$dataRoot = if ($env:BEAUTY_STUDIO_DATA) { $env:BEAUTY_STUDIO_DATA } else { Join-Path $env:LOCALAPPDATA 'BeautyStudioAI' }
$connection = Get-Content -LiteralPath (Join-Path $dataRoot 'connection.json') -Raw | ConvertFrom-Json
Start-Process "http://127.0.0.1:$($connection.port)/#$($connection.token)"
