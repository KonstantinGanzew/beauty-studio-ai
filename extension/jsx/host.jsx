/* ExtendScript / Photoshop 22+, ES3. No UXP APIs are required. */
var BSAI = BSAI || {};

BSAI.quote = function (value) {
    return '"' + String(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"')
        .replace(/\r/g, '\\r').replace(/\n/g, '\\n').replace(/\t/g, '\\t')
        .replace(/[\x00-\x1f]/g, function (c) {
            return '\\u' + ('0000' + c.charCodeAt(0).toString(16)).slice(-4);
        }) + '"';
};
BSAI.json = function (value) {
    var parts = [], key, i;
    if (value === null || typeof value === 'undefined') { return 'null'; }
    if (typeof value === 'string') { return BSAI.quote(value); }
    if (typeof value === 'boolean' || typeof value === 'number') { return String(value); }
    if (value instanceof Array) {
        for (i = 0; i < value.length; i++) { parts.push(BSAI.json(value[i])); }
        return '[' + parts.join(',') + ']';
    }
    for (key in value) {
        if (value.hasOwnProperty(key)) { parts.push(BSAI.quote(key) + ':' + BSAI.json(value[key])); }
    }
    return '{' + parts.join(',') + '}';
};
BSAI.doc = function (id) {
    for (var i = 0; i < app.documents.length; i++) {
        if (app.documents[i].id === id) { return app.documents[i]; }
    }
    throw new Error('Исходный документ закрыт. Создайте новый предпросмотр.');
};
BSAI.info = function () {
    if (!app.documents.length) { throw new Error('Откройте фотографию в Photoshop.'); }
    var doc = app.activeDocument;
    var profile = '';
    try { profile = doc.colorProfileName; } catch (untaggedProfile) {}
    return {id: doc.id, name: doc.name, width: doc.width.as('px'), height: doc.height.as('px'),
        bitDepth: doc.bitsPerChannel === BitsPerChannelType.SIXTEEN ? 16 : (doc.bitsPerChannel === BitsPerChannelType.EIGHT ? 8 : 32),
        version: app.version, profile: profile, historyID: BSAI.historyID(), layers: doc.layers.length};
};
BSAI.historyID = function () {
    var ref = new ActionReference();
    ref.putEnumerated(charIDToTypeID('HstS'), charIDToTypeID('Ordn'), charIDToTypeID('Trgt'));
    return executeActionGet(ref).getInteger(stringIDToTypeID('ID'));
};
BSAI.savePNG = function (doc, path) {
    var options = new PNGSaveOptions();
    options.interlaced = false;
    doc.saveAs(new File(path), options, true, Extension.LOWERCASE);
};
BSAI.color = function (level) {
    var color = new SolidColor();
    color.rgb.red = level; color.rgb.green = level; color.rgb.blue = level;
    return color;
};
BSAI.exportSnapshot = function (args) {
    var info = BSAI.info(), source = app.activeDocument, copy = null, maskDoc = null;
    if (source.mode !== DocumentMode.RGB || (source.bitsPerChannel !== BitsPerChannelType.EIGHT && source.bitsPerChannel !== BitsPerChannelType.SIXTEEN)) {
        throw new Error('Прототип принимает RGB 8/16 bit. Подготовьте отдельную копию документа.');
    }
    if (info.profile !== 'sRGB IEC61966-2.1' && info.profile !== 'sRGB built-in') {
        throw new Error('Для прототипа нужна копия в профиле sRGB IEC61966-2.1 (Convert to Profile).');
    }
    if (info.width * info.height > 60000000) { throw new Error('Максимальный размер — 60 MP.'); }
    var folder = new Folder(args.directory);
    if (!folder.exists || !/^[0-9a-f]{32}$/.test(args.job)) { throw new Error('Некорректное задание.'); }
    var oldDialogs = app.displayDialogs, selected = false;
    try { source.selection.bounds; selected = true; } catch (ignored) {}
    if (args.module === 'heal' && !selected) {
        throw new Error('Выделите несколько дефектов лассо. Автоматический поиск ещё не реализован.');
    }
    app.displayDialogs = DialogModes.NO;
    try {
        // Duplicate retains coordinates but Photoshop does not copy active selections.
        copy = source.duplicate('BSAI export ' + args.job, false);
        if (args.module === 'heal') {
            var alpha = copy.channels.add();
            alpha.name = 'BSAI selection';
            // Store directly into the OTHER document's channel. Source history is untouched.
            app.activeDocument = source;
            source.selection.store(alpha, SelectionType.REPLACE);
            app.activeDocument = copy;
            // Render the saved selection into pixels in the duplicate only.
            copy.selection.deselect();
            copy.activeChannels = copy.componentChannels;
            copy.flatten();
            copy.selection.selectAll();
            copy.selection.fill(BSAI.color(0), ColorBlendMode.NORMAL, 100, false);
            copy.selection.load(alpha, SelectionType.REPLACE);
            copy.selection.fill(BSAI.color(255), ColorBlendMode.NORMAL, 100, false);
            copy.selection.deselect();
            alpha.remove();
            copy.changeMode(ChangeMode.GRAYSCALE);
            copy.bitsPerChannel = BitsPerChannelType.EIGHT;
            BSAI.savePNG(copy, args.directory + '/selection.png');
            copy.close(SaveOptions.DONOTSAVECHANGES);
            copy = null;
            app.activeDocument = source;
            copy = source.duplicate('BSAI export ' + args.job, true);
        }
        copy.selection.deselect();
        copy.flatten();
        // Remove extra channels from the disposable copy; retain the sRGB profile.
        while (copy.channels.length > copy.componentChannels.length) {
            copy.channels[copy.channels.length - 1].remove();
        }
        BSAI.savePNG(copy, args.directory + '/input.png');
        copy.close(SaveOptions.DONOTSAVECHANGES);
        copy = null;
        app.activeDocument = source;
        info.snapshot = {docID: source.id, historyID: info.historyID,
            width: info.width, height: info.height, bitDepth: info.bitDepth, directory: args.directory, job: args.job};
        info.hasSelection = selected;
        return info;
    } finally {
        if (copy) { try { copy.close(SaveOptions.DONOTSAVECHANGES); } catch (ignored2) {} }
        if (maskDoc) { try { maskDoc.close(SaveOptions.DONOTSAVECHANGES); } catch (ignored3) {} }
        app.activeDocument = source;
        app.displayDialogs = oldDialogs;
    }
};
BSAI.makeMask = function () {
    var desc = new ActionDescriptor();
    desc.putClass(charIDToTypeID('Nw  '), charIDToTypeID('Chnl'));
    var at = new ActionReference();
    at.putEnumerated(charIDToTypeID('Chnl'), charIDToTypeID('Chnl'), charIDToTypeID('Msk '));
    desc.putReference(charIDToTypeID('At  '), at);
    desc.putEnumerated(charIDToTypeID('Usng'), charIDToTypeID('UsrM'), charIDToTypeID('RvlS'));
    executeAction(charIDToTypeID('Mk  '), desc, DialogModes.NO);
};
BSAI.applyInner = function () {
    var args = BSAI.pending, snapshot = args.snapshot, target = BSAI.doc(snapshot.docID);
    var effectDoc = null, maskDoc = null, channel = null, layer = null;
    try {
        if (args.module === 'defect_mask') {
            // A proposal is only a mask. An empty layer avoids any RGB16 import
            // rounding or repeated compositing of transparent source pixels.
            app.activeDocument = target;
            layer = target.artLayers.add();
        } else {
            effectDoc = app.open(new File(snapshot.directory + '/effect.png'));
        if (effectDoc.width.as('px') !== snapshot.width || effectDoc.height.as('px') !== snapshot.height) {
            throw new Error('Размер результата отличается от исходного документа.');
        }
        if (effectDoc.mode !== DocumentMode.RGB || effectDoc.bitsPerChannel !== target.bitsPerChannel) {
            throw new Error('Цветовой режим или разрядность результата отличаются от исходного документа.');
        }
        layer = effectDoc.activeLayer.duplicate(target, ElementPlacement.PLACEATBEGINNING);
        effectDoc.close(SaveOptions.DONOTSAVECHANGES); effectDoc = null;
        }
        app.activeDocument = target;
        target.activeLayer = layer;
        layer.name = 'BEAUTY STUDIO AI — ' + (args.module === 'defect_mask' ? 'HEAL PROPOSALS — REVIEW' : (args.module === 'heal' ? 'HEAL' : (args.module === 'white_teeth' ? 'WHITE TEETH' : (args.module === 'portrait_volumes' ? 'PORTRAIT VOLUMES — EXPERIMENT' : 'SKIN MASK'))));
        layer.opacity = args.strength * 100;
        layer.blendMode = BlendMode.NORMAL;
        maskDoc = app.open(new File(snapshot.directory + '/mask.png'));
        if (maskDoc.width.as('px') !== snapshot.width || maskDoc.height.as('px') !== snapshot.height) {
            throw new Error('Размер маски отличается от исходного документа.');
        }
        channel = maskDoc.channels[0].duplicate(target);
        maskDoc.close(SaveOptions.DONOTSAVECHANGES); maskDoc = null;
        app.activeDocument = target;
        target.activeChannels = target.componentChannels;
        target.activeLayer = layer;
        target.selection.load(channel, SelectionType.REPLACE);
        BSAI.makeMask();
        target.selection.deselect();
        channel.remove(); channel = null;
        target.activeChannels = target.componentChannels;
        BSAI.pendingResult = {docID: target.id, layerID: layer.id};
    } finally {
        if (effectDoc) { effectDoc.close(SaveOptions.DONOTSAVECHANGES); }
        if (maskDoc) { maskDoc.close(SaveOptions.DONOTSAVECHANGES); }
        if (channel) { try { channel.remove(); } catch (ignored) {} }
        app.activeDocument = target;
    }
};
BSAI.apply = function (args) {
    var snapshot = args.snapshot;
    if (!snapshot || snapshot.job !== args.job) { throw new Error('Предпросмотр устарел. Создайте его заново.'); }
    var target = BSAI.doc(snapshot.docID);
    if (app.activeDocument.id !== target.id) { throw new Error('Вернитесь в исходный документ.'); }
    if (BSAI.historyID() !== snapshot.historyID) {
        throw new Error('Документ изменился после предпросмотра. Повторите обработку.');
    }
    if (!(args.strength >= 0 && args.strength <= 1)) { throw new Error('Некорректная интенсивность.'); }
    var oldDialogs = app.displayDialogs, previous = target.activeHistoryState;
    app.displayDialogs = DialogModes.NO;
    BSAI.pending = args;
    try {
        target.suspendHistory('BEAUTY STUDIO AI', 'BSAI.applyInner()');
        var record = BSAI.pendingResult;
        return record;
    } catch (error) {
        target.activeHistoryState = previous;
        throw error;
    } finally { app.displayDialogs = oldDialogs; BSAI.pending = null; }
};
BSAI.findLayer = function (container, id) {
    for (var i = 0; i < container.layers.length; i++) {
        var layer = container.layers[i];
        if (layer.id === id) { return layer; }
        if (layer.typename === 'LayerSet') {
            var nested = BSAI.findLayer(layer, id);
            if (nested) { return nested; }
        }
    }
    return null;
};
BSAI.layerAction = function (args) {
    var doc = BSAI.doc(args.docID);
    if (app.activeDocument.id !== doc.id) { throw new Error('Вернитесь в документ с результатом.'); }
    var layer = BSAI.findLayer(doc, args.layerID);
    if (!layer) { throw new Error('Слой результата уже удалён.'); }
    doc.activeLayer = layer;
    if (args.action !== 'mask') { doc.activeChannels = doc.componentChannels; }
    if (args.action === 'visibility') { layer.visible = !!args.visible; }
    else if (args.action === 'opacity') {
        if (!(args.opacity >= 0 && args.opacity <= 100)) { throw new Error('Некорректная непрозрачность.'); }
        // Photoshop disables the DOM opacity setter on a hidden layer.
        var wasVisible = layer.visible;
        try { layer.visible = true; layer.opacity = args.opacity; }
        finally { layer.visible = wasVisible; }
    } else if (args.action === 'remove') {
        // Remove only the plugin layer; never undo unrelated user edits.
        layer.remove();
    } else if (args.action === 'mask') {
        doc.activeLayer = layer;
        var desc = new ActionDescriptor(), ref = new ActionReference();
        ref.putEnumerated(charIDToTypeID('Chnl'), charIDToTypeID('Chnl'), charIDToTypeID('Msk '));
        desc.putReference(charIDToTypeID('null'), ref);
        desc.putBoolean(charIDToTypeID('MkVs'), false);
        executeAction(charIDToTypeID('slct'), desc, DialogModes.NO);
    } else if (args.action === 'selection') {
        // Read the current user-edited layer mask, not the original prediction file.
        var selectionDescriptor = new ActionDescriptor(), destination = new ActionReference(), mask = new ActionReference();
        destination.putProperty(charIDToTypeID('Chnl'), charIDToTypeID('fsel'));
        selectionDescriptor.putReference(charIDToTypeID('null'), destination);
        mask.putEnumerated(charIDToTypeID('Chnl'), charIDToTypeID('Chnl'), charIDToTypeID('Msk '));
        selectionDescriptor.putReference(charIDToTypeID('T   '), mask);
        executeAction(charIDToTypeID('setd'), selectionDescriptor, DialogModes.NO);
        doc.activeChannels = doc.componentChannels;
        try { doc.selection.bounds; }
        catch (emptyMask) { throw new Error('В текущей маске нет выделяемых участков. Проверьте маску перед Heal.'); }
    } else { throw new Error('Неизвестное действие слоя.'); }
    return {ok: true};
};
BSAI.dispatch = function (method, args) {
    try {
        var allowed = {info: true, exportSnapshot: true, apply: true, layerAction: true};
        if (!allowed[method]) { throw new Error('Неизвестная команда.'); }
        return BSAI.json({ok: true, value: BSAI[method](args || {})});
    } catch (error) { return BSAI.json({ok: false, error: String(error.message || error)}); }
};
