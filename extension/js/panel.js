(function () {
    'use strict';
    var bridge = window.BeautyBridge;
    var state = {module: 'skin_mask', connected: false, busy: false, job: null, options: null,
        images: null, showMask: false, showProtection: false, layer: null, visible: true, ready: false, refineAvailable: false,
        teethAvailable: false, proposalsAvailable: false, volumesAvailable: false, layerModule: null, detailSkinAvailable: false, protectionBeforeTeeth: true, featherByModule: {skin_mask: '2', heal: '2', white_teeth: '1', defect_mask: '0', portrait_volumes: '2'}};
    function el(id) { return document.getElementById(id); }
    function show(id, visible) { el(id).classList.toggle('hidden', !visible); }
    function message(text, error) { el('message').textContent = text; el('message').classList.toggle('error', !!error); }
    function forcedProtection(module) { return module === 'white_teeth' || module === 'defect_mask' || module === 'portrait_volumes'; }
    function controls() {
        el('preview').disabled = !state.connected || state.busy || (state.module === 'white_teeth' && !state.teethAvailable) || (state.module === 'defect_mask' && !state.proposalsAvailable) || (state.module === 'portrait_volumes' && !state.volumesAvailable);
        el('apply').disabled = !state.ready || state.busy;
        el('connect').disabled = state.busy;
        el('showMask').disabled = !state.images;
        el('showProtection').disabled = !state.images;
        ['strength', 'region', 'threshold', 'feather', 'skinOnly', 'refineSkin', 'detailSkin', 'protectFeatures', 'featureMargin', 'teethThreshold', 'proposalThreshold', 'inputFile', 'maskFile'].forEach(function (id) { el(id).disabled = state.busy; });
        el('detailSkin').disabled = state.busy || !state.detailSkinAvailable || state.module === 'white_teeth' || state.module === 'portrait_volumes' || el('region').value === 'body' || (state.module === 'heal' && !el('skinOnly').checked);
        el('refineSkin').disabled = state.busy || state.module === 'white_teeth' || state.module === 'portrait_volumes' || !state.refineAvailable || (state.module === 'heal' && !el('skinOnly').checked);
        el('protectFeatures').disabled = state.busy || forcedProtection(state.module);
        el('featureMargin').disabled = state.busy || state.module === 'white_teeth' || !el('protectFeatures').checked;
        document.querySelectorAll('[data-module]').forEach(function (button) { var module = button.getAttribute('data-module'); button.disabled = state.busy || (module === 'white_teeth' && !state.teethAvailable) || (module === 'defect_mask' && !state.proposalsAvailable) || (module === 'portrait_volumes' && !state.volumesAvailable); });
        document.querySelectorAll('#layerControls button, #layerControls input').forEach(function (control) { control.disabled = state.busy; });
        show('selectMask', !!state.layer && state.layerModule === 'defect_mask');
        show('opacitySettings', state.layerModule !== 'defect_mask');
        show('toggleLayer', state.layerModule !== 'defect_mask');
        show('cancel', state.busy); show('progress', state.busy);
    }
    function options() { return {module: state.module, strength: state.module === 'defect_mask' ? 1 : Number(el('strength').value) / 100,
        photoshop_composite: bridge.cep,
        refine_skin: state.module !== 'white_teeth' && state.module !== 'portrait_volumes' && state.refineAvailable && el('refineSkin').checked && (state.module !== 'heal' || el('skinOnly').checked),
        region: state.module === 'portrait_volumes' ? 'face' : el('region').value, threshold: Number(el('threshold').value) / 100,
        feather: Number(el('feather').value), skin_only: state.module === 'defect_mask' || state.module === 'portrait_volumes' || el('skinOnly').checked,
        protect_features: forcedProtection(state.module) || el('protectFeatures').checked, feature_margin: Number(el('featureMargin').value),
        teeth_threshold: Number(el('teethThreshold').value), proposal_threshold: Number(el('proposalThreshold').value) / 100,
        detail_skin: state.module !== 'white_teeth' && state.module !== 'portrait_volumes' && state.detailSkinAvailable && el('detailSkin').checked && el('region').value !== 'body' && (state.module !== 'heal' || el('skinOnly').checked)}; }
    function invalidate() {
        if (state.ready) { message('Настройки изменились. Создайте новый предпросмотр.'); }
        state.ready = false; controls();
    }
    function draw() {
        if (!state.images) { return; }
        var canvas = el('previewCanvas'), ctx = canvas.getContext('2d');
        var before = state.images[0], after = state.images[1], mask = state.images[2];
        canvas.width = before.width; canvas.height = before.height;
        show('compareControls', !state.showMask && !state.showProtection);
        if (state.showProtection) { ctx.drawImage(state.images[3], 0, 0, canvas.width, canvas.height); return; }
        if (state.showMask) { ctx.drawImage(mask, 0, 0, canvas.width, canvas.height); return; }
        ctx.drawImage(before, 0, 0);
        var split = canvas.width * Number(el('split').value) / 100;
        ctx.save(); ctx.beginPath(); ctx.rect(split, 0, canvas.width - split, canvas.height); ctx.clip(); ctx.drawImage(after, 0, 0); ctx.restore();
        ctx.strokeStyle = '#e5c7b5'; ctx.lineWidth = Math.max(1, canvas.width / 400);
        ctx.beginPath(); ctx.moveTo(split, 0); ctx.lineTo(split, canvas.height); ctx.stroke();
    }
    async function connect() {
        message('Подключение к локальному сервису…');
        try {
            var health = await bridge.connect(); state.connected = true;
            if (!health.capabilities.face_protection) { throw new Error('Обновите и перезапустите сервис: эта панель требует поддержку защиты зон лица.'); }
            if (!health.capabilities.skin_refinement) { throw new Error('Обновите и перезапустите сервис: эта панель требует поддержку уточнения маски.'); }
            state.refineAvailable = ['encoder', 'encoder_data', 'decoder', 'decoder_data'].every(function (name) { return health.models['skin_refiner_' + name]; });
            state.teethAvailable = !!health.capabilities.white_teeth;
            state.proposalsAvailable = !!health.capabilities.heal_proposals;
            state.volumesAvailable = !!health.capabilities.portrait_volumes;
            document.querySelector('[data-module="portrait_volumes"]').title = state.volumesAvailable ? 'Экспериментальное усиление светотеневого объёма лица' : 'Обновите локальный сервис для Portrait Volumes.';
            document.querySelector('[data-module="defect_mask"]').title = state.proposalsAvailable ? 'Маска предложений для ручной проверки перед Heal' : 'Нужен дополнительный пакет подсказок Heal. См. HEAL_PROPOSALS.md.';
            state.detailSkinAvailable = !!health.capabilities.detailed_face_skin;
            el('detailSkin').title = state.detailSkinAvailable ? 'Нейросетевая маска кожи лица с отдельной маской тела' : 'Нужен дополнительный пакет модели лица. См. FACE_SKIN.md.';
            document.querySelector('[data-module="white_teeth"]').title = state.teethAvailable ? 'Экспериментальная сегментация и ограниченная коррекция зубов' : 'Нужен дополнительный пакет модели White Teeth. См. WHITE_TEETH.md.';
            el('connectionText').textContent = 'Локальный сервис · ' + health.version;
            el('statusDot').className = 'dot mint';
            message(health.models.skin && health.models.heal && health.models.face_landmarks ? 'Модели установлены. Можно начать обработку.' : 'Не все модели найдены. Запустите Setup.ps1.');
            el('refineSkin').title = state.refineAvailable ? '' : 'Для уточнения границ запустите Setup.ps1: нужны модели SAM2.';
        } catch (error) { state.connected = false; el('statusDot').className = 'dot error'; el('connectionText').textContent = 'Сервис недоступен'; message(error.message, true); }
        controls();
    }
    async function preview() {
        state.busy = true; state.ready = false; state.job = null; state.cancelRequested = false;
        el('progress').value = 0; el('warnings').textContent = ''; controls();
        var created = null;
        try {
            state.options = options();
            if (!bridge.cep && !el('inputFile').files[0]) { throw new Error('Выберите PNG-фотографию.'); }
            if (!bridge.cep && state.module === 'heal' && !el('maskFile').files[0]) { throw new Error('Для Heal выберите PNG-маску дефектов.'); }
            message('Подготовка снимка…');
            created = await bridge.request('POST', '/v1/jobs'); state.job = created.id;
            if (state.cancelRequested) { await bridge.request('POST', '/v1/jobs/' + created.id + '/cancel'); throw new Error('Обработка отменена.'); }
            if (bridge.cep) {
                var exported = await bridge.host('exportSnapshot', {directory: created.directory, job: created.id, module: state.module});
                state.snapshot = exported.snapshot;
            } else {
                await bridge.request('PUT', '/v1/jobs/' + created.id + '/upload/input', el('inputFile').files[0]);
                if (state.module === 'heal') { await bridge.request('PUT', '/v1/jobs/' + created.id + '/upload/selection', el('maskFile').files[0]); }
            }
            if (state.cancelRequested) { await bridge.request('POST', '/v1/jobs/' + created.id + '/cancel'); throw new Error('Обработка отменена.'); }
            var job = await bridge.request('POST', '/v1/jobs/' + created.id + '/run', state.options);
            while (['queued', 'running', 'cancelling'].indexOf(job.state) !== -1) {
                message(job.message); el('progress').value = job.progress;
                await new Promise(function (resolve) { setTimeout(resolve, 500); });
                job = await bridge.request('GET', '/v1/jobs/' + created.id);
            }
            if (job.state !== 'done') { throw new Error(job.message); }
            state.images = await Promise.all(['before.png', 'after.png', 'mask_preview.png', 'protection_preview.png'].map(function (filename) { return bridge.imageFor(job.id, filename); }));
            state.showMask = false; state.showProtection = false; state.ready = true;
            el('showMask').textContent = 'Маска'; el('showProtection').textContent = 'Защита';
            show('previewCanvas', true); show('emptyPreview', false); show('compareControls', true); draw();
            el('afterLabel').textContent = state.module === 'defect_mask' ? 'ПРЕДЛОЖЕНИЯ · НЕ РЕТУШЬ' : (state.module === 'skin_mask' ? 'МАСКА КОЖИ' : 'ПОСЛЕ');
            var provider = state.module === 'defect_mask' ? job.report.proposal_analysis.providers.join(' + ') : (state.module === 'white_teeth' ? job.report.teeth_analysis.providers.join(' + ') : (state.module === 'heal' ? job.report.heal_provider : job.report.skin_provider));
            if (state.module === 'portrait_volumes') { provider = job.report.volume_analysis.provider; }
            el('previewInfo').textContent = job.report.width + ' × ' + job.report.height + ' · ' + job.report.seconds + ' с · ' + provider;
            if (job.report.face_analysis.enabled) { el('previewInfo').textContent += ' · Лиц с защитой: ' + job.report.face_analysis.accepted; }
            el('warnings').textContent = job.report.warnings.join(' ');
            el('preview').textContent = 'Повторить обработку';
            message(state.module === 'portrait_volumes' ? 'Проверьте свет на лбу, щеках и носу, а также границы маски. Это эксперимент: макияж и пигментация могут влиять на оценку света. При необходимости уменьшите интенсивность.' : (state.module === 'defect_mask' ? 'Фиолетовым показаны предложения сети. Создайте слой, исправьте его маску и только затем передайте её в Heal. Родинки и веснушки могут быть выделены ошибочно.' : (state.module === 'white_teeth' ? 'Проверьте маску зубов и края губ. Модель может выделить только часть зубов; результат экспериментальный.' : (state.module === 'heal' ? 'Проверьте детали. Результат готов к применению.' : 'Зелёный цвет показывает кожу. Будет создана копия снимка с редактируемой маской.'))));
        } catch (error) { message(error.message, true); }
        finally { state.busy = false; controls(); }
    }
    async function apply() {
        state.busy = true; controls();
        try {
            if (bridge.cep) {
                state.layer = await bridge.host('apply', {job: state.job, snapshot: state.snapshot, module: state.options.module, strength: state.options.strength});
                state.layerModule = state.options.module;
                state.visible = true; el('toggleLayer').textContent = 'Показать до';
                el('opacity').value = Math.round(state.options.strength * 100); el('opacityValue').textContent = el('opacity').value + '%';
                show('layerControls', true); state.ready = false;
                message(state.layerModule === 'defect_mask' ? 'Создан пустой слой с маской предложений. Alt-клик по миниатюре маски показывает её в Photoshop. Исправьте маску, затем перенесите её в выделение для Heal.' : 'Создан отдельный слой с маской. Ctrl+Z отменяет добавление слоя.');
            } else {
                await bridge.download(state.job, (state.options.module === 'skin_mask' || state.options.module === 'defect_mask') ? 'mask.png' : 'result.png');
                message('Результат сохранён. Полноразмерные файлы и отчёт также находятся в локальной папке задания.');
            }
        } catch (error) { message(error.message, true); }
        finally { state.busy = false; controls(); }
    }
    async function layerAction(action, extra) {
        if (!state.layer) { return; }
        try { await bridge.host('layerAction', Object.assign({}, state.layer, {action: action}, extra || {})); }
        catch (error) { message(error.message, true); throw error; }
    }
    document.querySelectorAll('[data-module]').forEach(function (button) {
        button.addEventListener('click', function () {
            var nextModule = button.getAttribute('data-module');
            if (!forcedProtection(state.module) && forcedProtection(nextModule)) { state.protectionBeforeTeeth = el('protectFeatures').checked; el('protectFeatures').checked = true; }
            if (forcedProtection(state.module) && !forcedProtection(nextModule)) { el('protectFeatures').checked = state.protectionBeforeTeeth; }
            state.featherByModule[state.module] = el('feather').value;
            state.module = button.getAttribute('data-module'); invalidate();
            el('feather').value = state.featherByModule[state.module];
            document.querySelectorAll('[data-module]').forEach(function (item) { var selected = item === button; item.classList.toggle('selected', selected); item.setAttribute('aria-pressed', String(selected)); });
            el('settingsTitle').textContent = {skin_mask: 'Маска кожи', heal: 'Восстановление дефектов', white_teeth: 'Естественное отбеливание зубов · эксперимент', defect_mask: 'Предложения для маски Heal', portrait_volumes: 'Светотеневой объём лица · эксперимент'}[state.module];
            el('moduleHint').textContent = {skin_mask: 'Нейросеть выделяет кожу. Проверьте глаза, губы и границы маски перед ретушью.', heal: 'Обведите дефекты лассо или подготовьте проверенную маску через «HEAL · МАСКА». LaMa восстановит выбранные участки.', white_teeth: 'Нейросеть выделяет зубы внутри рта. Коррекция ослабляет тёплый оттенок и слегка повышает яркость. Проверьте маску: возможны пропуски и попадания на край губы.', defect_mask: 'Нейросеть предлагает участки внутри кожи. Это ещё не ретушь: родинки, веснушки, макияж и волосы могут попасть в маску. Проверьте и исправьте её перед Heal.', portrait_volumes: 'Нейросеть оценивает форму лица; коррекция мягко усиливает существующий светотеневой рисунок. Только лицо, без изменения его формы. Проверьте результат: макияж и пигментация могут повлиять на оценку света.'}[state.module];
            show('skinOnlyRow', state.module === 'heal');
            show('proposalSettings', state.module === 'defect_mask'); show('strengthSettings', state.module !== 'defect_mask');
            show('skinSettings', state.module !== 'white_teeth'); show('refineSkinRow', state.module !== 'white_teeth' && state.module !== 'portrait_volumes');
            show('regionRow', state.module !== 'portrait_volumes'); show('detailSkinRow', state.module !== 'portrait_volumes');
            show('featureMarginRow', state.module !== 'white_teeth'); show('teethSettings', state.module === 'white_teeth');
        });
    });
    ['strength', 'threshold', 'proposalThreshold'].forEach(function (id) { el(id).addEventListener('input', function () { el(id + 'Value').textContent = el(id).value + '%'; invalidate(); }); });
    ['region', 'feather', 'skinOnly', 'refineSkin', 'detailSkin', 'protectFeatures', 'featureMargin', 'teethThreshold', 'inputFile', 'maskFile'].forEach(function (id) { el(id).addEventListener('change', invalidate); });
    el('split').addEventListener('input', draw);
    el('showMask').addEventListener('click', function () { state.showMask = !state.showMask; state.showProtection = false; el('showProtection').textContent = 'Защита'; el('showMask').textContent = state.showMask ? 'Сравнение' : 'Маска'; draw(); });
    el('showProtection').addEventListener('click', function () { state.showProtection = !state.showProtection; state.showMask = false; el('showMask').textContent = 'Маска'; el('showProtection').textContent = state.showProtection ? 'Сравнение' : 'Защита'; draw(); });
    el('connect').addEventListener('click', connect); el('preview').addEventListener('click', preview); el('apply').addEventListener('click', apply);
    el('cancel').addEventListener('click', async function () {
        state.cancelRequested = true;
        if (!state.job) { return; }
        try { await bridge.request('POST', '/v1/jobs/' + state.job + '/cancel'); message('Отмена после текущего участка…'); }
        catch (error) { message(error.message, true); }
    });
    el('opacity').addEventListener('input', function () { el('opacityValue').textContent = el('opacity').value + '%'; });
    el('opacity').addEventListener('change', function () { layerAction('opacity', {opacity: Number(el('opacity').value)}).catch(function () {}); });
    el('toggleLayer').addEventListener('click', async function () {
        try { await layerAction('visibility', {visible: !state.visible}); state.visible = !state.visible; el('toggleLayer').textContent = state.visible ? 'Показать до' : 'Показать после'; } catch (ignored) {}
    });
    el('editMask').addEventListener('click', async function () { try { await layerAction('mask'); message('Маска слоя выбрана. Alt-клик по её миниатюре показывает маску. Белая кисть добавляет участки, чёрная исключает их.'); } catch (ignored) {} });
    el('selectMask').addEventListener('click', async function () {
        if (!state.layer || state.layerModule !== 'defect_mask') { return; }
        state.busy = true; controls();
        try {
            await layerAction('selection');
            state.busy = false; controls();
            document.querySelector('[data-module="heal"]').click();
            message('Текущая маска перенесена в выделение. Создайте предпросмотр Heal и проверьте восстановленные детали.');
        } catch (ignored) {}
        finally { state.busy = false; controls(); }
    });
    el('removeLayer').addEventListener('click', async function () { try { await layerAction('remove'); state.layer = null; show('layerControls', false); message('Слой результата удалён. Остальные слои сохранены.'); } catch (ignored) {} });
    if (!bridge.cep) { show('browserSource', true); el('apply').textContent = 'Сохранить PNG'; }
    controls(); connect();
}());
