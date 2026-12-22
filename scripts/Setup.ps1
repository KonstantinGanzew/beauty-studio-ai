[CmdletBinding()]
param([switch]$SkipModels, [switch]$Dev, [switch]$SkipPanel,
      [Alias('FaceParsingModelsArchive')][string]$WhiteTeethModelsArchive,
      [string]$BlemishProposalsModelsArchive)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectRoot '.runtime\python'
$pythonExe = Join-Path $runtimeDir 'python.exe'
$downloads = Join-Path $projectRoot '.runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

function Download-Checked([string]$Url, [string]$Destination, [string]$Hash) {
    if ((Test-Path -LiteralPath $Destination) -and (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Hash) { return }
    & curl.exe --fail --location --retry 3 --silent --show-error --output $Destination $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    if ((Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -ne $Hash) { throw "Checksum mismatch: $Destination" }
}

if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host 'Installing private Python 3.12.10 (no system Python changes)...'
    $archive = Join-Path $downloads 'python.zip'
    Download-Checked 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' $archive '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
    Expand-Archive -LiteralPath $archive -DestinationPath $runtimeDir -Force
}
Set-Content -LiteralPath (Join-Path $runtimeDir 'python312._pth') -Encoding ASCII -Value @('python312.zip','.','Lib\site-packages','..\..','import site')
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
if (-not (Test-Path -LiteralPath (Join-Path $runtimeDir 'Lib\site-packages\pip\__init__.py'))) {
    # Versioned pip wheel, rather than a mutable get-pip bootstrap script.
    $wheel = Join-Path $downloads 'pip-25.1.1-py3-none-any.whl'
    $metadata = Invoke-RestMethod -Uri 'https://pypi.org/pypi/pip/25.1.1/json'
    $release = $metadata.urls | Where-Object { $_.filename -eq 'pip-25.1.1-py3-none-any.whl' } | Select-Object -First 1
    Download-Checked $release.url $wheel $release.digests.sha256
    $bootstrap = "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('pip',run_name='__main__')"
    & $pythonExe -c $bootstrap $wheel install --no-warn-script-location --disable-pip-version-check $wheel
    if ($LASTEXITCODE -ne 0) { throw 'pip installation failed' }
}
$requirements = Join-Path $projectRoot 'requirements.lock.txt'
if ($Dev) { $requirements = Join-Path $projectRoot 'requirements-dev.txt' }
if (-not (Test-Path -LiteralPath $requirements)) { $requirements = Join-Path $projectRoot 'requirements.txt' }
& $pythonExe -m pip install --no-warn-script-location --disable-pip-version-check -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
if (-not $SkipModels) {
    & $pythonExe -m beautystudio download-models
    if ($LASTEXITCODE -ne 0) { throw 'Model download or verification failed' }
}
if ($WhiteTeethModelsArchive) {
    & $pythonExe (Join-Path $PSScriptRoot 'install_face_parser.py') $WhiteTeethModelsArchive
    if ($LASTEXITCODE -ne 0) { throw 'White Teeth model installation failed' }
}
if ($BlemishProposalsModelsArchive) {
    & $pythonExe (Join-Path $PSScriptRoot 'install_blemish_proposals.py') $BlemishProposalsModelsArchive
    if ($LASTEXITCODE -ne 0) { throw 'Heal proposal model installation failed' }
}
if (-not $SkipPanel) { & (Join-Path $PSScriptRoot 'Install-Panel.ps1') }
Write-Host 'Setup complete. Run scripts\Start-Service.ps1 or open BEAUTY STUDIO AI in Photoshop.'
