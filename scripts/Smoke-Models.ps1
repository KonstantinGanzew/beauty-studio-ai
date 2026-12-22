[CmdletBinding()]
param([ValidateSet('auto','cpu')][string]$Device = 'cpu')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$artifacts = Join-Path $projectRoot '.artifacts'
New-Item -ItemType Directory -Force -Path $artifacts | Out-Null
$portrait = Join-Path $artifacts 'astronaut.png'
if (-not (Test-Path -LiteralPath $portrait)) {
    & curl.exe --fail --location --silent --show-error --output $portrait 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png'
    if ($LASTEXITCODE -ne 0) { throw 'Public test portrait download failed' }
}
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
& (Join-Path $projectRoot '.runtime\python\python.exe') (Join-Path $PSScriptRoot 'smoke_models.py') --device $Device
if ($LASTEXITCODE -ne 0) { throw 'Model smoke test failed' }
