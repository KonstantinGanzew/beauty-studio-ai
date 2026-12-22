[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$InputFile,
      [Parameter(Mandatory=$true)][string]$ReviewDirectory,
      [Parameter(Mandatory=$true)][string]$OutputPsd,
      [string]$VerificationDirectory,
      [switch]$CloseAfterSave)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.runtime\python\python.exe'
$sourcePath = (Resolve-Path -LiteralPath $InputFile).Path
$reviewPath = (Resolve-Path -LiteralPath $ReviewDirectory).Path
$outputPath = [IO.Path]::GetFullPath($OutputPsd)
if ([IO.Path]::GetExtension($outputPath) -ine '.psd' -or (Test-Path -LiteralPath $outputPath)) {
    throw 'Choose a new .psd file. Existing files are never overwritten.'
}
if (-not (Test-Path -LiteralPath (Split-Path -Parent $outputPath) -PathType Container)) {
    throw 'Create the destination directory first.'
}
$verificationPath = ''
if ($VerificationDirectory) {
    $verificationPath = [IO.Path]::GetFullPath($VerificationDirectory)
    if (Test-Path -LiteralPath $verificationPath) { throw 'Use a new verification directory.' }
}
Push-Location $root
try {
    $validated = & $python -m scripts.retouch_document --input $sourcePath --review $reviewPath
    if ($LASTEXITCODE -ne 0) { throw 'Retouch review validation failed; Photoshop was not changed.' }
    $paths = $validated | ConvertFrom-Json
} finally { Pop-Location }
if ($verificationPath) { New-Item -ItemType Directory -Path $verificationPath | Out-Null }
$config = @{source=$paths.source.Replace('\','/');review=$paths.review.Replace('\','/');
    output=$outputPath.Replace('\','/');strength=$paths.strength;
    verification=$verificationPath.Replace('\','/');closeAfterSave=[bool]$CloseAfterSave} | ConvertTo-Json -Compress
$hostSource = Get-Content -LiteralPath (Join-Path $root 'extension\jsx\host.jsx') -Raw -Encoding UTF8
$retouchSource = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'retouch_host.jsx') -Raw -Encoding UTF8
$app = New-Object -ComObject Photoshop.Application
$result = $app.DoJavaScript($hostSource + "`n" + $retouchSource + "`nBSAI.json(BSAI.retouchStudy(" + $config + '));')
if ($verificationPath) {
    [IO.File]::WriteAllText((Join-Path $verificationPath 'host-report.json'), $result, (New-Object Text.UTF8Encoding($false)))
}
Write-Output $result
