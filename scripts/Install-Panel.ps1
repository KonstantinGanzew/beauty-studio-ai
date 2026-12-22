[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$extensionRoot = Join-Path $env:APPDATA 'Adobe\CEP\extensions'
$target = Join-Path $extensionRoot 'com.beautystudio.ai'
$dataRoot = Join-Path $env:LOCALAPPDATA 'BeautyStudioAI'
New-Item -ItemType Directory -Force -Path $target,$dataRoot | Out-Null
$backup = Join-Path $dataRoot 'panel-registry-backup.json'
$states = @()
foreach ($version in @('10','11','12')) {
    $key = "HKCU:\Software\Adobe\CSXS.$version"
    $current = Get-ItemProperty -LiteralPath $key -Name PlayerDebugMode -ErrorAction SilentlyContinue
    $states += @{ key=$key; existed=($null -ne $current); value=if ($current) { $current.PlayerDebugMode } else { $null } }
}
if (-not (Test-Path -LiteralPath $backup)) { $states | ConvertTo-Json | Set-Content -LiteralPath $backup -Encoding UTF8 }
Copy-Item -Path (Join-Path $projectRoot 'extension\*') -Destination $target -Recurse -Force
@{root=$projectRoot} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $target 'installed-config.json') -Encoding UTF8
foreach ($version in @('10','11','12')) {
    $key = "HKCU:\Software\Adobe\CSXS.$version"
    New-Item -Path $key -Force | Out-Null
    New-ItemProperty -LiteralPath $key -Name PlayerDebugMode -Value '1' -PropertyType String -Force | Out-Null
}
Write-Host "Panel installed: $target"
Write-Host 'CEP developer mode enabled for this Windows user. Previous values were saved for uninstall.'
Write-Host 'Restart Photoshop. Window > Extensions (Legacy) > BEAUTY STUDIO AI.'
