[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidateSet('CheckTarget','Register','Unregister')][string]$Action,
    [Parameter(Mandatory=$true)][string]$Root,
    [switch]$SkipPanel
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$appRoot = [IO.Path]::GetFullPath($Root).TrimEnd('\')
$metadataRoot = Join-Path $appRoot '.installer'
$manifestFile = Join-Path $metadataRoot 'payload.json'
$ownerFile = Join-Path $metadataRoot 'installed.json'
$uninstallStateFile = Join-Path $metadataRoot 'uninstall-state.json'
$panelStateFile = Join-Path $metadataRoot 'panel-restore.json'
$panelRoot = Join-Path $env:APPDATA 'Adobe\CEP\extensions\com.beautystudio.ai'
$dataRoot = Join-Path $env:LOCALAPPDATA 'BeautyStudioAI'

function Assert-NoReparse([string]$Path) {
    $currentPath = [IO.Path]::GetFullPath($Path)
    while ($currentPath) {
        try { $attributes = [IO.File]::GetAttributes($currentPath) }
        catch [IO.FileNotFoundException] { $attributes = 0 }
        catch [IO.DirectoryNotFoundException] { $attributes = 0 }
        if ($attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point is not supported: $currentPath" }
        $parentPath = [IO.Path]::GetDirectoryName($currentPath)
        if ($parentPath -eq $currentPath) { break }
        $currentPath = $parentPath
    }
}
function Local-Path([string]$Relative) {
    if ([IO.Path]::IsPathRooted($Relative) -or $Relative.Contains(':')) { throw 'Absolute inventory path refused.' }
    $resolvedPath = [IO.Path]::GetFullPath((Join-Path $appRoot $Relative))
    if (-not $resolvedPath.StartsWith($appRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Inventory path escapes installation.' }
    Assert-NoReparse $resolvedPath
    return $resolvedPath
}
function Hash([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-','').ToLowerInvariant() }
    finally { $stream.Dispose(); $algorithm.Dispose() }
}
function Read-Json([string]$Path) { return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
function Write-Json([string]$Path, $Value) {
    $Value | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $Path -Encoding UTF8
}
function Check-Target {
    if ($appRoot -eq [IO.Path]::GetPathRoot($appRoot).TrimEnd('\')) { throw 'A drive root is not an installation directory.' }
    Assert-NoReparse $appRoot
    if (Test-Path -LiteralPath $appRoot) {
        if (-not (Test-Path -LiteralPath $appRoot -PathType Container)) { throw 'Installation destination is a file.' }
        if (@(Get-ChildItem -LiteralPath $appRoot -Force).Count) { throw 'Choose an empty directory. Existing files are never overwritten; uninstall the previous managed installation first.' }
    }
}
function Read-Manifest {
    Assert-NoReparse $appRoot
    $manifest = Read-Json $manifestFile
    if ($manifest.product -ne 'BEAUTY STUDIO AI' -or $manifest.version -ne '0.44.0' -or $manifest.revision -ne 1) { throw 'Unsupported installation manifest.' }
    $seen = @{}
    foreach ($entry in $manifest.files) {
        $path = Local-Path $entry.path
        if ($seen.ContainsKey($path)) { throw 'Duplicate inventory path.' }
        $seen[$path] = $true
        if ($entry.sha256 -notmatch '^[a-f0-9]{64}$' -or $entry.bytes -lt 0) { throw 'Invalid inventory entry.' }
    }
    return $manifest
}
function Save-PreviousPanel {
    $result = @()
    Assert-NoReparse $panelRoot
    if (Test-Path -LiteralPath $panelRoot) {
        # Refuse a tree with links before traversing a nested directory.
        $pending = New-Object 'System.Collections.Generic.Queue[string]'
        $pending.Enqueue($panelRoot)
        while ($pending.Count) {
            $directory = $pending.Dequeue()
            foreach ($item in Get-ChildItem -LiteralPath $directory -Force) {
                Assert-NoReparse $item.FullName
                if ($item.PSIsContainer) { $pending.Enqueue($item.FullName); continue }
                $relative = $item.FullName.Substring($panelRoot.Length + 1)
                $backup = Local-Path ('.installer\previous-panel\' + $relative)
                New-Item -ItemType Directory -Force -Path ([IO.Path]::GetDirectoryName($backup)) | Out-Null
                Copy-Item -LiteralPath $item.FullName -Destination $backup
                $result += @{path=$relative; sha256=(Hash $backup)}
            }
        }
    }
    return $result
}
function Registry-States {
    $states = @()
    foreach ($version in @('10','11','12')) {
        $key = "HKCU:\Software\Adobe\CSXS.$version"
        $item = Get-ItemProperty -LiteralPath $key -Name PlayerDebugMode -ErrorAction SilentlyContinue
        $states += @{key=$key; existed=($null -ne $item); value=if ($item) {$item.PlayerDebugMode} else {$null}}
    }
    return $states
}
function Panel-Path([string]$Relative) {
    if ([IO.Path]::IsPathRooted($Relative) -or $Relative.Contains(':')) { throw 'Absolute panel path refused.' }
    $resolvedPath = [IO.Path]::GetFullPath((Join-Path $panelRoot $Relative))
    if (-not $resolvedPath.StartsWith($panelRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Panel path escapes target.' }
    Assert-NoReparse $resolvedPath
    return $resolvedPath
}
function Publish-Json([string]$Path, $Value) {
    Assert-NoReparse $Path
    $temporary = $Path + '.' + [Guid]::NewGuid().ToString('N') + '.tmp'
    try {
        Write-Json $temporary $Value
        if (Test-Path -LiteralPath $Path) { [IO.File]::Replace($temporary, $Path, [NullString]::Value) }
        else { [IO.File]::Move($temporary, $Path) }
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    }
}
function Assert-PanelEntry($Entry) {
    Assert-NoReparse $Entry.destination
    if (Test-Path -LiteralPath $Entry.destination) {
        if (-not (Test-Path -LiteralPath $Entry.destination -PathType Leaf)) { throw 'Panel destination is not a file.' }
        $actual = Hash $Entry.destination
        if ($actual -ne $Entry.installed -and $actual -ne $Entry.previous) { throw 'Panel file changed; preserve it and resolve the conflict before retrying.' }
    }
}
function Restore-Panel($Owner, $Manifest) {
    $config = Panel-Path 'installed-config.json'
    Assert-NoReparse $panelStateFile
    $recovering = Test-Path -LiteralPath $panelStateFile
    if ($recovering) {
        $state = Read-Json $panelStateFile
        if ($state.product -ne 'BEAUTY STUDIO AI' -or $state.root -ne $appRoot -or $state.panel_root -ne $panelRoot -or
            $state.owner_sha256 -ne (Hash $ownerFile) -or $state.manifest_sha256 -ne (Hash $manifestFile) -or
            $state.config_sha256 -notmatch '^[a-f0-9]{64}$' -or $state.phase -notin @('pending','complete')) { throw 'Invalid panel recovery state.' }
        # Backups may already be gone after a later payload deletion failure.
        # A completed panel transaction must not overwrite subsequent user edits.
        if ($state.phase -eq 'complete') { return }
    } else {
        if (-not (Test-Path -LiteralPath $config)) { return }
        if ((Read-Json $config).root -ne $appRoot) { Write-Output 'Another installation owns the panel; keeping it.'; return }
        $state = @{product='BEAUTY STUDIO AI'; root=$appRoot; panel_root=$panelRoot;
            owner_sha256=(Hash $ownerFile); manifest_sha256=(Hash $manifestFile);
            config_sha256=(Hash $config); phase='pending'}
    }
    $operations = @{}
    foreach ($entry in $Manifest.files | Where-Object { $_.path.StartsWith('extension/') }) {
        $destination = Panel-Path $entry.path.Substring(10)
        if ($destination -eq $config -or $operations.ContainsKey($destination)) { throw 'Duplicate panel payload path.' }
        $operations[$destination] = @{destination=$destination; installed=$entry.sha256; previous=$null; backup=$null}
    }
    $operations[$config] = @{destination=$config; installed=$state.config_sha256; previous=$null; backup=$null}
    $seenPrevious = @{}
    foreach ($entry in $Owner.previous_panel) {
        $destination = Panel-Path $entry.path
        if ($seenPrevious.ContainsKey($destination) -or $entry.sha256 -notmatch '^[a-f0-9]{64}$') { throw 'Invalid previous panel inventory.' }
        $seenPrevious[$destination] = $true
        $backup = Local-Path ('.installer\previous-panel\' + $entry.path)
        if ((Hash $backup) -ne $entry.sha256) { throw 'Previous panel backup changed; refusing partial restore.' }
        if (-not $operations.ContainsKey($destination)) {
            $operations[$destination] = @{destination=$destination; installed=$null; previous=$null; backup=$null}
        }
        $operations[$destination].previous = $entry.sha256
        $operations[$destination].backup = $backup
    }
    # Validate all destinations before changing the first one, including custom
    # previous-panel files that are absent from this release's payload.
    foreach ($entry in $operations.Values) { Assert-PanelEntry $entry }
    foreach ($entry in $Owner.registry_states) {
        if ($entry.key -notmatch '^HKCU:\\Software\\Adobe\\CSXS\.(10|11|12)$') { throw 'Unexpected registry backup.' }
    }
    if (-not $recovering) { Publish-Json $panelStateFile $state }
    # Keep the installed configuration until every other file is restored. The
    # journal recognizes both installed and restored bytes if a later copy fails.
    $ordered = @($operations.Values | Where-Object { $_.destination -ne $config } | Sort-Object { $_.destination })
    $ordered += $operations[$config]
    foreach ($entry in $ordered) {
        Assert-PanelEntry $entry
        if ($entry.previous) {
            if ((Test-Path -LiteralPath $entry.destination) -and (Hash $entry.destination) -eq $entry.previous) { continue }
            New-Item -ItemType Directory -Force -Path ([IO.Path]::GetDirectoryName($entry.destination)) | Out-Null
            $temporary = $entry.destination + '.bsai-restore-' + [Guid]::NewGuid().ToString('N') + '.tmp'
            try {
                # Stage on the destination volume. File.Copy refuses an existing
                # temporary name; replacement cannot expose a half-copied file.
                [IO.File]::Copy($entry.backup, $temporary, $false)
                if ((Hash $temporary) -ne $entry.previous) { throw 'Staged panel file failed verification.' }
                Assert-PanelEntry $entry
                if (Test-Path -LiteralPath $entry.destination) { [IO.File]::Replace($temporary, $entry.destination, [NullString]::Value) }
                else { [IO.File]::Move($temporary, $entry.destination) }
            } finally {
                if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
            }
        } elseif (Test-Path -LiteralPath $entry.destination) {
            Remove-Item -LiteralPath $entry.destination -Force
        }
    }
    foreach ($entry in $Owner.registry_states) {
        if ($entry.key -notmatch '^HKCU:\\Software\\Adobe\\CSXS\.(10|11|12)$') { throw 'Unexpected registry backup.' }
        $current = Get-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode -ErrorAction SilentlyContinue
        if ($current -and $current.PlayerDebugMode -eq '1') {
            if ($entry.existed) { Set-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode -Value $entry.value }
            else { Remove-ItemProperty -LiteralPath $entry.key -Name PlayerDebugMode }
        }
    }
    $registryBackup = Join-Path $dataRoot 'panel-registry-backup.json'
    if (-not $Owner.registry_backup_existed -and (Test-Path -LiteralPath $registryBackup)) {
        if ($Owner.created_registry_backup_sha256 -and (Hash $registryBackup) -eq $Owner.created_registry_backup_sha256) { Remove-Item -LiteralPath $registryBackup }
    }
    $state.phase = 'complete'
    Publish-Json $panelStateFile $state
}
function Stop-OwnedService {
    $connectionFile = Join-Path $dataRoot 'connection.json'
    if (-not (Test-Path -LiteralPath $connectionFile)) { return }
    $connection = Read-Json $connectionFile
    if ($connection.root -ne $appRoot) { return }
    $serviceProcess = Get-Process -Id $connection.pid -ErrorAction SilentlyContinue
    if (-not $serviceProcess) { return }
    $expectedPython = Local-Path '.runtime\python\python.exe'
    if ($serviceProcess.Path -ne $expectedPython) { throw 'Service PID belongs to another executable.' }
    $base = "http://127.0.0.1:$($connection.port)"
    $headers = @{Authorization="Bearer $($connection.token)"}
    $jobsRoot = Join-Path $dataRoot 'jobs'
    if (Test-Path -LiteralPath $jobsRoot) {
        foreach ($directory in Get-ChildItem -LiteralPath $jobsRoot -Directory) {
            if ($directory.Name -notmatch '^[a-f0-9]{32}$') { continue }
            try { $job = Invoke-RestMethod -Uri "$base/v1/jobs/$($directory.Name)" -Headers $headers -TimeoutSec 5 }
            catch {
                if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 404) { continue }
                throw 'Could not verify local job state; service and files were kept.'
            }
            if ($job.state -in @('created','queued','running','cancelling')) { throw 'A retouching job is active or awaiting input. Finish or cancel it before uninstalling.' }
        }
    }
    Invoke-RestMethod -Method Post -Uri "$base/v1/shutdown" -Headers $headers -ContentType 'application/json' -Body '{}' -TimeoutSec 5 | Out-Null
    if (-not $serviceProcess.WaitForExit(15000)) { throw 'Service did not finish shutting down; files were kept.' }
}
function Register-Installation {
    if (Test-Path -LiteralPath $ownerFile) { throw 'Installation already registered.' }
    $manifest = Read-Manifest
    $verifiedCount = 0
    foreach ($entry in $manifest.files) {
        $path = Local-Path $entry.path
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing payload: $($entry.path)" }
        if ((Get-Item -LiteralPath $path).Length -ne $entry.bytes -or (Hash $path) -ne $entry.sha256) { throw "Payload verification failed: $($entry.path)" }
        $verifiedCount++
        if ($verifiedCount % 1000 -eq 0) { Write-Output "Verified $verifiedCount payload files..." }
    }
    $owner = @{product='BEAUTY STUDIO AI'; root=$appRoot; manifest_sha256=(Hash $manifestFile);
        panel_installed=(-not $SkipPanel); previous_panel=@(); registry_states=@();
        registry_backup_existed=$false; created_registry_backup_sha256=$null; state='preparing'}
    if (-not $SkipPanel) {
        $owner.previous_panel = @(Save-PreviousPanel)
        $owner.registry_states = @(Registry-States)
        $registryBackup = Join-Path $dataRoot 'panel-registry-backup.json'
        $owner.registry_backup_existed = Test-Path -LiteralPath $registryBackup
    }
    Write-Json $ownerFile $owner
    try {
        if (-not $SkipPanel) {
            & (Local-Path 'scripts\Install-Panel.ps1')
            if (Test-Path -LiteralPath $registryBackup) { $owner.created_registry_backup_sha256 = Hash $registryBackup }
        }
        $owner.state = 'ready'
        Write-Json $ownerFile $owner
    } catch {
        if (-not $SkipPanel) { Restore-Panel $owner $manifest }
        throw
    }
    Write-Output 'Installation verified. Photos, models and processing stay local.'
}
function Finish-Unregister {
    Assert-NoReparse $uninstallStateFile
    $state = Read-Json $uninstallStateFile
    if ($state.product -ne 'BEAUTY STUDIO AI' -or $state.root -ne $appRoot -or $state.phase -ne 'payload-removed') { throw 'Invalid uninstall recovery state.' }
    $expected = @('.installer/payload.json', '.installer/installed.json')
    if (@($state.files).Count -ne 2) { throw 'Invalid uninstall recovery inventory.' }
    $seen = @{}
    foreach ($entry in $state.files) {
        if ($entry.path -notin $expected -or $seen.ContainsKey($entry.path) -or $entry.sha256 -notmatch '^[a-f0-9]{64}$') { throw 'Invalid uninstall recovery entry.' }
        $seen[$entry.path] = $true
        $path = Local-Path $entry.path
        if ((Test-Path -LiteralPath $path) -and (Hash $path) -ne $entry.sha256) { throw 'Uninstall metadata changed; recovery was stopped.' }
    }
    # Keep the recovery record until NSIS finishes. A failed deletion can then be
    # retried even when the other metadata file or installed helper is gone.
    foreach ($entry in $state.files) {
        $path = Local-Path $entry.path
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
    }
    Write-Output 'Owned payload and installation metadata removed. Recovery state retained for the uninstaller.'
}
function Unregister-Installation {
    Assert-NoReparse $appRoot
    if (Test-Path -LiteralPath $uninstallStateFile) { Finish-Unregister; return }
    $owner = Read-Json $ownerFile
    if ($owner.product -ne 'BEAUTY STUDIO AI' -or $owner.root -ne $appRoot -or $owner.manifest_sha256 -ne (Hash $manifestFile)) { throw 'Installation ownership or manifest changed; no files removed.' }
    $manifest = Read-Manifest
    Stop-OwnedService
    if ($owner.panel_installed) { Restore-Panel $owner $manifest }
    $entries = @($manifest.files)
    foreach ($entry in $owner.previous_panel) { $entries += @{path=('.installer/previous-panel/' + $entry.path); sha256=$entry.sha256} }
    # Validate every target before the first deletion. Never recursively remove a user tree.
    foreach ($entry in $entries) { $null = Local-Path $entry.path }
    $directories = @{}
    $preserved = 0
    foreach ($entry in $entries) {
        $path = Local-Path $entry.path
        if (Test-Path -LiteralPath $path) {
            if ((Hash $path) -eq $entry.sha256) { Remove-Item -LiteralPath $path -Force }
            else { $preserved++ }
        }
        $directory = [IO.Path]::GetDirectoryName($path)
        while ($directory -and $directory -ne $appRoot) {
            $directories[$directory] = $true
            $directory = [IO.Path]::GetDirectoryName($directory)
        }
    }
    foreach ($directory in ($directories.Keys | Sort-Object Length -Descending)) {
        Assert-NoReparse $directory
        if ((Test-Path -LiteralPath $directory) -and -not @(Get-ChildItem -LiteralPath $directory -Force).Count) { Remove-Item -LiteralPath $directory -Force }
    }
    $state = @{product='BEAUTY STUDIO AI'; root=$appRoot; phase='payload-removed'; files=@(
        @{path='.installer/payload.json'; sha256=(Hash $manifestFile)},
        @{path='.installer/installed.json'; sha256=(Hash $ownerFile)})}
    # Publish a complete record with one same-directory rename. A leftover
    # temporary record after process interruption never authorizes deletion.
    $temporaryState = Local-Path ('.installer/uninstall-state-' + [Guid]::NewGuid().ToString('N') + '.tmp')
    try {
        Write-Json $temporaryState $state
        Move-Item -LiteralPath $temporaryState -Destination $uninstallStateFile
    } finally {
        if (Test-Path -LiteralPath $temporaryState) { Remove-Item -LiteralPath $temporaryState -Force }
    }
    Finish-Unregister
    Write-Output "Owned files removed. Modified files preserved: $preserved. User photos, results and unknown files were kept."
}
try {
    switch ($Action) {
        'CheckTarget' { Check-Target }
        'Register' { Register-Installation }
        'Unregister' { Unregister-Installation }
    }
    exit 0
} catch {
    # Do not log request headers, connection JSON or tokens.
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    exit 1
}
