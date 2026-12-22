/* Research bridge: native Photoshop residuals avoid PNG rounding of signed details.
   Load after extension/jsx/host.jsx. ES3 / Photoshop 22+ API; 22.x not yet tested. */
BSAI.frequencyInner = function () {
    var args = BSAI.frequencyPending, target = BSAI.doc(args.docID);
    var source = null, base = null, positive = null, negative = null, group = null;
    try {
        source = target.duplicate('BSAI Frequency Source', true);
        source.flatten();
        base = app.open(new File(args.basePath));
        if (base.mode !== DocumentMode.RGB || base.bitsPerChannel !== target.bitsPerChannel ||
                base.width.as('px') !== target.width.as('px') || base.height.as('px') !== target.height.as('px')) {
            throw new Error('Frequency base dimensions or depth differ from the source.');
        }
        if (base.colorProfileName !== target.colorProfileName) {
            base.convertProfile(target.colorProfileName, Intent.RELATIVECOLORIMETRIC, true, false);
        }
        positive = source.duplicate('BSAI Frequency Positive', true);
        app.activeDocument = base;
        var subtractBase = base.activeLayer.duplicate(positive, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = positive;
        subtractBase.blendMode = BlendMode.SUBTRACT;
        positive.flatten();
        negative = base.duplicate('BSAI Frequency Negative', true);
        app.activeDocument = source;
        var subtractSource = source.activeLayer.duplicate(negative, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = negative;
        subtractSource.blendMode = BlendMode.SUBTRACT;
        negative.flatten();
        app.activeDocument = target;
        group = target.layerSets.add();
        group.name = 'BEAUTY STUDIO AI - FREQUENCY - EXPERIMENT';
        group.blendMode = BlendMode.NORMAL;
        group.opacity = 100;
        app.activeDocument = base;
        var baseLayer = base.activeLayer.duplicate(target, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = target;
        baseLayer.move(group, ElementPlacement.INSIDE);
        baseLayer.name = 'BASE - neural structure';
        baseLayer.blendMode = BlendMode.NORMAL;
        app.activeDocument = positive;
        var positiveLayer = positive.activeLayer.duplicate(target, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = target;
        positiveLayer.move(group, ElementPlacement.INSIDE);
        positiveLayer.name = 'DETAIL +';
        positiveLayer.blendMode = BlendMode.LINEARDODGE;
        app.activeDocument = negative;
        var negativeLayer = negative.activeLayer.duplicate(target, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = target;
        negativeLayer.move(group, ElementPlacement.INSIDE);
        negativeLayer.name = 'DETAIL -';
        negativeLayer.blendMode = BlendMode.SUBTRACT;
        target.activeLayer = group;
        BSAI.frequencyResult = {docID: target.id, groupID: group.id, baseID: baseLayer.id,
            positiveID: positiveLayer.id, negativeID: negativeLayer.id};
    } finally {
        var temporary = [negative, positive, base, source];
        for (var i = 0; i < temporary.length; i++) {
            if (temporary[i]) { try { temporary[i].close(SaveOptions.DONOTSAVECHANGES); } catch (ignored) {} }
        }
        app.activeDocument = target;
    }
};
BSAI.applyFrequencyStudy = function (args) {
    var target = BSAI.doc(args.docID);
    if (app.activeDocument.id !== target.id || BSAI.historyID() !== args.historyID) {
        throw new Error('Document changed since the frequency snapshot.');
    }
    if (target.mode !== DocumentMode.RGB || (target.bitsPerChannel !== BitsPerChannelType.EIGHT &&
            target.bitsPerChannel !== BitsPerChannelType.SIXTEEN)) { throw new Error('Use RGB8/16.'); }
    var previous = target.activeHistoryState, dialogs = app.displayDialogs;
    app.displayDialogs = DialogModes.NO;
    BSAI.frequencyPending = args;
    try {
        target.suspendHistory('BEAUTY STUDIO AI Frequency', 'BSAI.frequencyInner()');
        return BSAI.frequencyResult;
    } catch (error) {
        target.activeHistoryState = previous;
        throw error;
    } finally { BSAI.frequencyPending = null; app.displayDialogs = dialogs; }
};
