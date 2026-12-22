[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$extensionRoot = [IO.Path]::GetFullPath((Join-Path $env:APPDATA 'Adobe\CEP\extensions'))
$target = [IO.Path]::GetFullPath((Join-Path $extensionRoot 'com.beautystudio.ai'))
if ([IO.Path]::GetDirectoryName($target) -ne $extensionRoot -or [IO.Path]::GetFileName($target) -ne 'com.beautystudio.ai') { throw 'Unsafe uninstall target.' }
if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
$backup = Join-Path $env:LOCALAPPDATA 'BeautyStudioAI\panel-registry-backup.json'
if (Test-Path -LiteralPath $backup) {
    foreach ($entry in (Get-Content -LiteralPath $backup -Raw | ConvertFrom-Json)) {
        if ($entry.key -notmatch '^HKCU:\\Software\\Adobe\\CSXS\.(10|11|12)$') { throw 'Unexpected registry backup.' }
        $current = Get-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode -ErrorAction SilentlyContinue
        if ($current -and $current.PlayerDebugMode -eq '1') {
            if ($entry.existed) { Set-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode -Value $entry.value }
            else { Remove-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode }
        }
    }
    Remove-Item -LiteralPath $backup
}
Write-Host 'Panel removed. Source code, runtime, models and local results were kept.'
