/* Separate research helper; no automatic Heal entry is registered in the panel. */
BSAI.retouchStudy = function (config) {
    var previous=app.documents.length?app.activeDocument:null, target=null;
    var dialogs=app.displayDialogs, inner=BSAI.applyInner, succeeded=false;
    function saveView(name) {
        app.activeDocument=target;
        var copy=target.duplicate('BSAI retouch verification',true);
        try {copy.flatten();BSAI.savePNG(copy,config.verification+'/'+name+'.png');}
        finally {copy.close(SaveOptions.DONOTSAVECHANGES);app.activeDocument=target;}
    }
    try {
        if(new File(config.output).exists){throw new Error('Destination already exists.');}
        var paths=[config.source,config.review+'/effect.png',config.review+'/mask.png'];
        // Never allow the temporary-file import code to close an existing user document.
        for(var i=0;i<app.documents.length;i++){
            var name=null;
            try{name=app.documents[i].fullName.fsName.toLowerCase();}catch(unsaved){}
            for(var j=0;j<paths.length;j++){
                if(name===new File(paths[j]).fsName.toLowerCase()){
                    throw new Error('An input is already open. Use separate saved PNG snapshots.');
                }
            }
        }
        app.displayDialogs=DialogModes.NO;
        target=app.open(new File(config.source));
        var info=BSAI.info(), originalState=target.activeHistoryState;
        var statesBefore=target.historyStates.length, layersBefore=target.layers.length;
        if(config.verification){saveView('baseline');}
        BSAI.applyInner=function(){
            inner();
            app.activeDocument.activeLayer.name='BEAUTY STUDIO AI - RETOUCHFORMER RESEARCH';
        };
        var ids=BSAI.apply({module:'heal',job:'retouch-research',strength:config.strength,
            snapshot:{docID:target.id,historyID:BSAI.historyID(),width:info.width,height:info.height,
                      directory:config.review,job:'retouch-research'}});
        var appliedState=target.activeHistoryState, statesAfter=target.historyStates.length;
        var layer=BSAI.findLayer(target,ids.layerID);
        var ref=new ActionReference();ref.putIdentifier(charIDToTypeID('Lyr '),layer.id);
        var desc=executeActionGet(ref), maskKey=stringIDToTypeID('hasUserMask');
        var hasMask=desc.hasKey(maskKey)&&desc.getBoolean(maskKey);
        var undoOK=null;
        if(config.verification){
            saveView('result');
            target.activeHistoryState=originalState;
            undoOK=target.layers.length===layersBefore&&BSAI.historyID()===info.historyID;
            saveView('undo');
            target.activeHistoryState=appliedState;
            layer=BSAI.findLayer(target,ids.layerID);
            layer.opacity=0;saveView('opacity-0');
            layer.opacity=config.strength*50;saveView('opacity-half');
            target.activeHistoryState=appliedState;
        }
        var options=new PhotoshopSaveOptions();options.layers=true;options.embedColorProfile=true;
        target.saveAs(new File(config.output),options,false,Extension.LOWERCASE);
        succeeded=true;
        return {version:app.version,output:config.output,ids:ids,open:!config.closeAfterSave,
            has_user_mask:hasMask,strength:config.strength,layers:target.layers.length,
            states_before:statesBefore,states_after_apply:statesAfter,
            single_history_entry:statesAfter===statesBefore+1,undo_verified:undoOK,
            undo_method:config.verification?'previous-document-history-state':null};
    } finally {
        BSAI.applyInner=inner;
        if(target&&(!succeeded||config.closeAfterSave)){target.close(SaveOptions.DONOTSAVECHANGES);}
        if(previous&&(!succeeded||config.closeAfterSave)){app.activeDocument=previous;}
        app.displayDialogs=dialogs;
    }
};
