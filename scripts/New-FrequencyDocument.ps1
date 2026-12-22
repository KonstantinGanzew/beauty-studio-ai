[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$InputFile,
      [Parameter(Mandatory=$true)][string]$ReviewDirectory,
      [Parameter(Mandatory=$true)][string]$OutputPsd,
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
Push-Location $root
try {
    $validated = & $python -m scripts.frequency_document --input $sourcePath --review $reviewPath
    if ($LASTEXITCODE -ne 0) { throw 'Frequency review validation failed; Photoshop was not changed.' }
    $paths = $validated | ConvertFrom-Json
} finally { Pop-Location }
$config = @{source=$paths.source.Replace('\','/');base=$paths.base.Replace('\','/');
            output=$outputPath.Replace('\','/');closeAfterSave=[bool]$CloseAfterSave} | ConvertTo-Json -Compress
$hostSource = Get-Content -LiteralPath (Join-Path $root 'extension\jsx\host.jsx') -Raw -Encoding UTF8
$frequencySource = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'frequency_host.jsx') -Raw -Encoding UTF8
$script = @'
(function(){
    var config=BSAI.frequencyDocumentConfig, previous=app.documents.length?app.activeDocument:null;
    var target=null, dialogs=app.displayDialogs, succeeded=false, existing=[];
    for(var i=0;i<app.documents.length;i++){existing.push(app.documents[i].id);}
    try {
        if(new File(config.output).exists){throw new Error('Destination already exists.');}
        app.displayDialogs=DialogModes.NO;
        var opened=app.open(new File(config.source));
        for(var j=0;j<existing.length;j++){
            if(opened.id===existing[j]){throw new Error('Source is already open. Use a separate saved PNG snapshot.');}
        }
        target=opened;
        var ids=BSAI.applyFrequencyStudy({docID:target.id,historyID:BSAI.historyID(),basePath:config.base});
        var options=new PhotoshopSaveOptions();options.layers=true;options.embedColorProfile=true;
        target.saveAs(new File(config.output),options,false,Extension.LOWERCASE);
        succeeded=true;
        return BSAI.json({version:app.version,output:config.output,ids:ids,open:!config.closeAfterSave});
    } finally {
        if(target&&(!succeeded||config.closeAfterSave)){target.close(SaveOptions.DONOTSAVECHANGES);}
        if(previous&&(!succeeded||config.closeAfterSave)){app.activeDocument=previous;}
        app.displayDialogs=dialogs;
    }
})();
'@
$app = New-Object -ComObject Photoshop.Application
$result = $app.DoJavaScript($hostSource + "`n" + $frequencySource + "`nBSAI.frequencyDocumentConfig=" + $config + ";`n" + $script)
Write-Output $result
