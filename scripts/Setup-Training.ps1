[CmdletBinding()]
param([ValidateSet('cpu','cuda')][string]$Device = 'cpu')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run scripts\Setup.ps1 first.' }
# Windows cannot replace a loaded Torch DLL/PYD. Report the owning processes before pip mutates files.
$torchDirectory = Join-Path $projectRoot '.runtime\python\Lib\site-packages\torch\'
$torchOwners = @()
foreach ($trainingProcess in (Get-Process -Name python -ErrorAction SilentlyContinue)) {
    try {
        foreach ($loadedModule in $trainingProcess.Modules) {
            if ($loadedModule.FileName.StartsWith($torchDirectory, [StringComparison]::OrdinalIgnoreCase)) {
                $torchOwners += $trainingProcess.Id
                break
            }
        }
    } catch { Write-Verbose "Unable to inspect process $($trainingProcess.Id)." }
}
if ($torchOwners.Count -gt 0) {
    throw "PyTorch is loaded by process IDs $($torchOwners -join ', '). Finish these training/tests before changing the Torch build."
}
$indexUrl = 'https://download.pytorch.org/whl/cpu'
$torchVersion = 'torch==2.7.1+cpu'
if ($Device -eq 'cuda') { $indexUrl = 'https://download.pytorch.org/whl/cu128'; $torchVersion = 'torch==2.7.1+cu128' }
& $pythonExe -m pip install --upgrade --disable-pip-version-check --no-warn-script-location $torchVersion --index-url $indexUrl
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $pythonExe -m pip install --disable-pip-version-check --no-warn-script-location -r (Join-Path $projectRoot 'requirements-training.txt')
if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed' }
Write-Host 'Offline training tools installed. See docs\TRAINING.md.'
