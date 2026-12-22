param([string]$Workspace, [string]$Proposals)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Run scripts\Setup.ps1 first to install the local runtime.'
}
if (-not $Workspace) {
    $Workspace = Join-Path $projectRoot 'data\local\scin-acne-annotation-v1\workspace.json'
}
if (-not (Test-Path -LiteralPath $Workspace)) {
    throw 'Workspace not found. Run: .runtime\python\python.exe -m training.acquire_scin'
}
$workspacePath = (Resolve-Path -LiteralPath $Workspace).Path
$editorArguments = @('-X','utf8','-m','training.annotate',$workspacePath,'--open')
if ($Proposals) {
    $proposalPath = (Resolve-Path -LiteralPath $Proposals).Path
    $editorArguments += @('--proposals',$proposalPath)
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath @editorArguments
    if ($LASTEXITCODE -ne 0) { throw 'Annotation editor stopped with an error.' }
} finally {
    Pop-Location
}
