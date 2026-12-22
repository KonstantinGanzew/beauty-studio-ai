[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
& (Join-Path $projectRoot '.runtime\python\python.exe') (Join-Path $PSScriptRoot 'build_source.py')
if ($LASTEXITCODE -ne 0) { throw 'Source package failed' }
