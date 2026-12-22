$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.runtime\python\python.exe'
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Push-Location $projectRoot
try {
    & $pythonExe -m ruff check beautystudio training scripts tests
    if ($LASTEXITCODE -ne 0) { throw 'Lint failed' }
    & $pythonExe -m pytest -q -m 'not models'
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
} finally { Pop-Location }
