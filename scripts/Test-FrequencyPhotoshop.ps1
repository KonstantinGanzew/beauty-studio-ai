[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$InputFile,
      [Parameter(Mandatory=$true)][string]$BaseFile,
      [Parameter(Mandatory=$true)][string]$OutputDirectory,
      [switch]$ForceNativeExtremes)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.runtime\python\python.exe'
$sourcePath = (Resolve-Path -LiteralPath $InputFile).Path
$basePath = (Resolve-Path -LiteralPath $BaseFile).Path
$sourceHash = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
$baseHash = (Get-FileHash -LiteralPath $basePath -Algorithm SHA256).Hash.ToLowerInvariant()
$destination = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $destination) { throw 'Use a new Photoshop verification directory.' }
New-Item -ItemType Directory -Path $destination | Out-Null
$config = @{source=$sourcePath.Replace('\','/');base=$basePath.Replace('\','/');output=$destination.Replace('\','/')} | ConvertTo-Json -Compress
$hostSource = Get-Content -LiteralPath (Join-Path $root 'extension\jsx\host.jsx') -Raw -Encoding UTF8
$frequencySource = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'frequency_host.jsx') -Raw -Encoding UTF8
$helper = @'
BSAI.frequencySaveView=function(doc,name){
    app.activeDocument=doc;
    var copy=doc.duplicate('BSAI Frequency Verification',true);
    try{copy.flatten();BSAI.savePNG(copy,BSAI.frequencyTestConfig.output+'/'+name+'.png');}
    finally{copy.close(SaveOptions.DONOTSAVECHANGES);app.activeDocument=doc;}
};
'@
$app = New-Object -ComObject Photoshop.Application
$oldDialogs = $app.DisplayDialogs
$ownedID = $null
function Invoke-Frequency([string]$Script) {
    return $app.DoJavaScript($hostSource + "`n" + $frequencySource + "`n" + $helper + "`nBSAI.frequencyTestConfig=" + $config + ";`n" + $Script)
}
$previousID = Invoke-Frequency "app.documents.length?app.activeDocument.id:0;"
try {
    $initial = Invoke-Frequency "app.displayDialogs=DialogModes.NO;app.open(new File(BSAI.frequencyTestConfig.source));BSAI.json({id:app.activeDocument.id,layers:app.activeDocument.layers.length,historyID:BSAI.historyID(),states:app.activeDocument.historyStates.length});" | ConvertFrom-Json
    $ownedID = $initial.id
    if ($ForceNativeExtremes) {
        $initial = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;var oldUnits=app.preferences.rulerUnits;try{app.preferences.rulerUnits=Units.PIXELS;d.selection.select([[0,0],[8,0],[8,8],[0,8]]);d.selection.fill(BSAI.color(255));d.selection.select([[8,0],[16,0],[16,8],[8,8]]);d.selection.fill(BSAI.color(0));d.selection.deselect();}finally{app.preferences.rulerUnits=oldUnits;}return BSAI.json({id:d.id,layers:d.layers.length,historyID:BSAI.historyID(),states:d.historyStates.length});})();" | ConvertFrom-Json
    }
    $null = Invoke-Frequency "BSAI.frequencySaveView(BSAI.doc($ownedID),'baseline');"
    $applied = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;var ids=BSAI.applyFrequencyStudy({docID:d.id,historyID:BSAI.historyID(),basePath:BSAI.frequencyTestConfig.base});BSAI.frequencyAppliedState=d.activeHistoryState;return BSAI.json({ids:ids,states:d.historyStates.length});})();" | ConvertFrom-Json
    $groupID = $applied.ids.groupID
    $appliedIndex = $applied.states - 1
    $positiveID = $applied.ids.positiveID
    $negativeID = $applied.ids.negativeID
    $null = Invoke-Frequency "BSAI.frequencySaveView(BSAI.doc($ownedID),'reconstructed');"
    # Select exactly the immediately preceding document history state. The global
    # undo action can be unavailable after a disposable export document closes.
    $undone = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;if(d.historyStates.length<2){throw new Error('No previous document history state.');}d.activeHistoryState=d.historyStates[d.historyStates.length-2];return BSAI.json({layers:d.layers.length,historyID:BSAI.historyID()});})();" | ConvertFrom-Json
    $null = Invoke-Frequency "BSAI.frequencySaveView(BSAI.doc($ownedID),'undo');"
    $null = Invoke-Frequency "app.activeDocument=BSAI.doc($ownedID);app.activeDocument.activeHistoryState=app.activeDocument.historyStates[$appliedIndex];"
    foreach ($opacity in @(0,65)) {
        $null = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;BSAI.findLayer(d,$groupID).opacity=$opacity;BSAI.frequencySaveView(d,'opacity-$opacity');})();"
    }
    $null = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;BSAI.findLayer(d,$groupID).opacity=100;BSAI.findLayer(d,$positiveID).visible=false;BSAI.frequencySaveView(d,'without-positive');})();"
    $null = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;BSAI.findLayer(d,$positiveID).visible=true;BSAI.findLayer(d,$negativeID).visible=false;BSAI.frequencySaveView(d,'without-negative');})();"
    $null = Invoke-Frequency "(function(){var d=BSAI.doc($ownedID);app.activeDocument=d;d.activeHistoryState=d.historyStates[$appliedIndex];var options=new PhotoshopSaveOptions();options.layers=true;options.embedColorProfile=true;d.saveAs(new File(BSAI.frequencyTestConfig.output+'/layers.psd'),options,true,Extension.LOWERCASE);})();"
    if ((Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $sourceHash -or
        (Get-FileHash -LiteralPath $basePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $baseHash) { throw 'Input files changed during Photoshop validation.' }
    $report = @{version=$app.Version;ids=$applied.ids;layers_before=$initial.layers;layers_after_undo=$undone.layers;
        source_sha256=$sourceHash;base_sha256=$baseHash;input_files_unchanged=$true;native_extremes=[bool]$ForceNativeExtremes;
        history_before=$initial.historyID;history_after_undo=$undone.historyID;
        states_before=$initial.states;states_after_apply=$applied.states;
        undo_method='previous-document-history-state';
        single_undo=($undone.layers -eq $initial.layers -and $undone.historyID -eq $initial.historyID -and $applied.states -eq ($initial.states + 1));
        group_blend='normal';positive_blend='linear-dodge';negative_blend='subtract'} | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText((Join-Path $destination 'host-report.json'), $report, (New-Object Text.UTF8Encoding($false)))
    & $python (Join-Path $PSScriptRoot 'frequency_fixture.py') verify $destination
    if ($LASTEXITCODE -ne 0) { throw 'Frequency reconstruction verification failed; inspect the saved report.' }
} finally {
    if ($ownedID) { $null = Invoke-Frequency "BSAI.doc($ownedID).close(SaveOptions.DONOTSAVECHANGES);" }
    if ($previousID -and $previousID -ne '0') { $null = Invoke-Frequency "try{app.activeDocument=BSAI.doc($previousID);}catch(ignored){};" }
    $app.DisplayDialogs = $oldDialogs
}
