[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.runtime\python\python.exe'
$destination = Join-Path $projectRoot '.runtime\marigold-audit'
if (!(Test-Path -LiteralPath $python)) { throw 'Run Setup.ps1 and Setup-Training.ps1 first.' }
& $python -c 'import torch; print(torch.__version__)'
if ($LASTEXITCODE -ne 0) { throw 'The separate PyTorch training environment is required.' }
if (!(Test-Path -LiteralPath $destination)) {
    & $python -m pip install --no-deps --only-binary=:all: --require-hashes --target $destination -r (Join-Path $projectRoot 'requirements-marigold-research.lock.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Optional research wheel installation failed.' }
}
& $python (Join-Path $PSScriptRoot 'check_marigold_environment.py')
if ($LASTEXITCODE -ne 0) { throw 'Optional research dependency verification failed.' }
Write-Host 'Research dependencies are ready. See docs/INTRINSIC_RESEARCH.md before acquiring model weights.'
