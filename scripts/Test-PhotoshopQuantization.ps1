[CmdletBinding()]
param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.runtime\python\python.exe'
$job = [guid]::NewGuid().ToString('N')
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root ".artifacts\quantization-$job" }
$directory = [IO.Path]::GetFullPath($OutputDirectory)
& $python (Join-Path $PSScriptRoot 'quantization_fixture.py') create $directory
if ($LASTEXITCODE -ne 0) { throw 'Fixture creation failed; choose a new output directory.' }
$jsonDirectory = $directory.Replace('\','/') | ConvertTo-Json -Compress
$hostSource = Get-Content (Join-Path $root 'extension\jsx\host.jsx') -Raw -Encoding UTF8
$app = New-Object -ComObject Photoshop.Application
function Invoke-Host([string]$Script) { return $app.DoJavaScript($hostSource + "`n" + $Script) }
$oldDialogs = $app.DisplayDialogs
$ownedID = $null
try {
    $initial = Invoke-Host "app.displayDialogs=DialogModes.NO; app.open(new File($jsonDirectory+'/fixture.png')); BSAI.dispatch('info');" | ConvertFrom-Json
    if (-not $initial.ok) { throw $initial.error }
    $ownedID = $initial.value.id
    $export = Invoke-Host "BSAI.dispatch('exportSnapshot',{directory:$jsonDirectory,job:'$job',module:'portrait_volumes'});" | ConvertFrom-Json
    if (-not $export.ok) { throw $export.error }
    $null = Invoke-Host "(function(){var d=app.open(new File($jsonDirectory+'/effect.png'));try{BSAI.savePNG(d,$jsonDirectory+'/effect-roundtrip.png');}finally{d.close(SaveOptions.DONOTSAVECHANGES);}}());"
    $payload = @{snapshot=$export.value.snapshot;job=$job;module='portrait_volumes';strength=0.7} | ConvertTo-Json -Compress -Depth 10
    $applied = Invoke-Host "BSAI.dispatch('apply',$payload);" | ConvertFrom-Json
    if (-not $applied.ok) { throw $applied.error }
    foreach ($opacity in @(0,64,179,255)) {
        $percent = ($opacity * 100 / 255).ToString([Globalization.CultureInfo]::InvariantCulture)
        $null = Invoke-Host "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;d.activeLayer.opacity=$percent;var c=d.duplicate('BSAI quantization',true);try{c.flatten();BSAI.savePNG(c,$jsonDirectory+'/host-$opacity.png');}finally{c.close(SaveOptions.DONOTSAVECHANGES);}}());"
    }
    & $python (Join-Path $PSScriptRoot 'quantization_fixture.py') verify $directory
    if ($LASTEXITCODE -ne 0) { throw 'Native RGB16 quantization verification failed.' }
    Write-Output "Verified Photoshop $($export.value.version): $directory"
} finally {
    if ($ownedID) { $null = Invoke-Host "BSAI.doc($ownedID).close(SaveOptions.DONOTSAVECHANGES);" }
    $app.DisplayDialogs = $oldDialogs
}
