[CmdletBinding()]
param([ValidateSet('auto','cpu')][string]$Device = 'cpu', [ValidateSet(8,16)][int]$BitDepth = 8,
      [ValidateSet('skin_mask','heal','white_teeth','defect_mask','portrait_volumes')][string]$Module = 'heal', [switch]$DetailSkin,
      [string]$InputPng)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.runtime\python\python.exe'
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$fixture = Join-Path $projectRoot '.artifacts\skin-smoke-2\input.png'
if ($InputPng) { $fixture = (Resolve-Path -LiteralPath $InputPng).Path }
if (-not (Test-Path -LiteralPath $fixture)) { throw 'First run scripts\Smoke-Models.ps1 to prepare the public test portrait.' }
$job = [guid]::NewGuid().ToString('N')
$jobDir = Join-Path $projectRoot ".artifacts\photoshop-$job"
New-Item -ItemType Directory -Force -Path $jobDir | Out-Null
if ($BitDepth -eq 16) {
    $fixture16 = Join-Path $jobDir 'fixture16.png'
    & $pythonExe (Join-Path $PSScriptRoot 'make_rgb16_fixture.py') $fixture $fixture16
    if ($LASTEXITCODE -ne 0) { throw 'RGB16 fixture creation failed.' }
    $fixture = $fixture16
}
$app = New-Object -ComObject Photoshop.Application
$originalDialogs = $app.DisplayDialogs
$hostSource = Get-Content -LiteralPath (Join-Path $projectRoot 'extension\jsx\host.jsx') -Raw -Encoding UTF8
function Invoke-Host([string]$Script) { return $app.DoJavaScript($hostSource + "`n" + $Script) }
$docID = $null
$fixtureJson = $fixture.Replace('\','/') | ConvertTo-Json -Compress
$directoryJson = $jobDir.Replace('\','/') | ConvertTo-Json -Compress
try {
    $select = if ($Module -eq 'heal') { 'app.activeDocument.selection.select([[218,91],[233,91],[233,106],[218,106]]);' } else { '' }
    $initial = Invoke-Host "app.displayDialogs=DialogModes.NO; app.open(new File($fixtureJson)); $select BSAI.dispatch('info');" | ConvertFrom-Json
    if (-not $initial.ok) { throw $initial.error }
    $docID = $initial.value.id
    if ($initial.value.bitDepth -ne $BitDepth) { throw 'Photoshop opened the wrong sample depth.' }
    $export = Invoke-Host "BSAI.dispatch('exportSnapshot', {directory:$directoryJson,job:'$job',module:'$Module'});" | ConvertFrom-Json
    if (-not $export.ok) { throw $export.error }
    Write-Host "Export OK: Photoshop $($export.value.version), $($export.value.width)x$($export.value.height)"
    $current = Invoke-Host "BSAI.dispatch('info');" | ConvertFrom-Json
    if ($current.value.historyID -ne $initial.value.historyID -or $current.value.layers -ne $initial.value.layers) { throw 'Export modified the source.' }
    $env:BSAI_SMOKE_JOB = $jobDir; $env:BSAI_SMOKE_DEVICE = $Device
    $jobArguments = @($jobDir,'--device',$Device,'--module',$Module)
    if ($DetailSkin) { $jobArguments += '--detail-skin' }
    & $pythonExe (Join-Path $PSScriptRoot 'run_job.py') @jobArguments
    if ($LASTEXITCODE -ne 0) { throw 'Inference failed' }
    $payload = @{job=$job; snapshot=$export.value.snapshot; module=$Module; strength=0.7} | ConvertTo-Json -Compress -Depth 10
    $applied = Invoke-Host "BSAI.dispatch('apply', $payload);" | ConvertFrom-Json
    if (-not $applied.ok) { throw $applied.error }
    $layer = $applied.value
    $result = Invoke-Host "String(app.activeDocument.layers.length === $($initial.value.layers + 1)) + '|' + String(Math.abs(app.activeDocument.activeLayer.opacity - 70) < 0.25);"
    if ($result -ne 'true|true') { throw "Layer import failed: $result" }
    $hostResult = (Join-Path $jobDir 'host-result.png').Replace('\','/') | ConvertTo-Json -Compress
    $null = Invoke-Host "var copy = app.activeDocument.duplicate('BSAI compare', true); copy.flatten(); BSAI.savePNG(copy, $hostResult); copy.close(SaveOptions.DONOTSAVECHANGES);"
    & $pythonExe (Join-Path $PSScriptRoot 'check_host_result.py') $jobDir
    if ($LASTEXITCODE -ne 0) { throw 'Photoshop composite differs from the preview' }
    $undoCheck = Invoke-Host "(function () { var doc=app.activeDocument, applied=doc.activeHistoryState; doc.activeHistoryState=doc.historyStates[doc.historyStates.length-2]; var valid=doc.layers.length === $($initial.value.layers); doc.activeHistoryState=applied; return String(valid && doc.layers.length === $($initial.value.layers + 1)); }());"
    if ($undoCheck -ne 'true') { throw 'Layer and mask application was not one undo step.' }
    if ($Module -eq 'defect_mask') {
        $layerJson = @{docID=$layer.docID; layerID=$layer.layerID; action='mask'} | ConvertTo-Json -Compress
        $maskResult = Invoke-Host "BSAI.dispatch('layerAction', $layerJson);" | ConvertFrom-Json
        if (-not $maskResult.ok) { throw $maskResult.error }
        # Replace the neural mask with a deterministic user edit in the actual Photoshop mask channel.
        $null = Invoke-Host "(function () { var d=app.activeDocument; d.selection.selectAll(); d.selection.fill(BSAI.color(0),ColorBlendMode.NORMAL,100,false); d.selection.deselect(); d.selection.select([[20,30],[28,30],[28,36],[20,36]],SelectionType.REPLACE,0,false); d.selection.fill(BSAI.color(255),ColorBlendMode.NORMAL,100,false); d.selection.deselect(); d.activeChannels=d.componentChannels; }());"
        $selectionJson = @{docID=$layer.docID; layerID=$layer.layerID; action='selection'} | ConvertTo-Json -Compress
        $selected = Invoke-Host "BSAI.dispatch('layerAction', $selectionJson);" | ConvertFrom-Json
        if (-not $selected.ok) { throw $selected.error }
        $bounds = Invoke-Host "(function () { var b=app.activeDocument.selection.bounds; return [b[0].as('px'),b[1].as('px'),b[2].as('px'),b[3].as('px')].join(','); }());"
        if ($bounds -ne '20,30,28,36') { throw "Current edited mask was not selected: $bounds" }
        $editedDir = Join-Path $jobDir 'edited-mask'
        New-Item -ItemType Directory -Path $editedDir | Out-Null
        $editedJson = $editedDir.Replace('\','/') | ConvertTo-Json -Compress
        $edited = Invoke-Host "BSAI.dispatch('exportSnapshot', {directory:$editedJson,job:'$job',module:'heal'});" | ConvertFrom-Json
        if (-not $edited.ok) { throw $edited.error }
        & $pythonExe (Join-Path $PSScriptRoot 'check_proposal_selection.py') $jobDir
        if ($LASTEXITCODE -ne 0) { throw 'Edited mask selection did not round-trip.' }
        $foreign = Invoke-Host "(function () { var d=app.activeDocument, other=app.documents.add(20,20,72,'BSAI document guard'); try { return BSAI.dispatch('layerAction',$selectionJson); } finally { other.close(SaveOptions.DONOTSAVECHANGES); app.activeDocument=d; } }());" | ConvertFrom-Json
        if ($foreign.ok) { throw 'Selection was allowed in another document.' }
        $null = Invoke-Host "BSAI.dispatch('layerAction',$layerJson);"
        $null = Invoke-Host "(function () { var d=app.activeDocument; d.selection.selectAll(); d.selection.fill(BSAI.color(0),ColorBlendMode.NORMAL,100,false); d.selection.deselect(); d.activeChannels=d.componentChannels; }());"
        $empty = Invoke-Host "BSAI.dispatch('layerAction',$selectionJson);" | ConvertFrom-Json
        if ($empty.ok) { throw 'Empty edited mask was accepted for Heal.' }
        Write-Host 'PASS: one-step undo, current edited mask selected, empty mask and foreign document rejected.'
    }
    foreach ($action in @(@{action='mask'}, @{action='visibility';visible=$false}, @{action='opacity';opacity=55}, @{action='remove'})) {
        $action.docID = $layer.docID; $action.layerID = $layer.layerID
        $actionJson = $action | ConvertTo-Json -Compress
        $actionResult = Invoke-Host "BSAI.dispatch('layerAction', $actionJson);" | ConvertFrom-Json
        if (-not $actionResult.ok) { throw "$($action.action): $($actionResult.error)" }
    }
    $count = Invoke-Host "String(app.activeDocument.layers.length === $($initial.value.layers));"
    if ($count -ne 'true') { throw 'Result removal changed other layers' }
    $stale = Invoke-Host "BSAI.dispatch('apply', $payload);" | ConvertFrom-Json
    if ($stale.ok) { throw 'Stale preview was accepted' }
    Write-Host 'PASS: original preserved, real inference, layer + editable mask, opacity, visibility, removal, stale preview rejected.'
    $detailSuffix = if ($DetailSkin) { '-detail' } else { '' }
    @{photoshop=$export.value.version; module=$Module; detail_skin=[bool]$DetailSkin; bit_depth=$BitDepth; export=$true; real_inference=$true; layer_mask=$true; single_undo=$true; source_unchanged=$true; stale_rejected=$true; proposal_selection_verified=($Module -eq 'defect_mask'); job=$jobDir} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $projectRoot ".artifacts\photoshop-test-$Module-$BitDepth$detailSuffix.json") -Encoding UTF8
} finally {
    if ($docID) { $null = Invoke-Host "BSAI.doc($docID).close(SaveOptions.DONOTSAVECHANGES);" }
    $app.DisplayDialogs = $originalDialogs
    Remove-Item Env:\BSAI_SMOKE_JOB,Env:\BSAI_SMOKE_DEVICE -ErrorAction SilentlyContinue
}
