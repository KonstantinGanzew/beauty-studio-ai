/* CEP 10 uses Chromium 74 / Node 12. Keep syntax compatible. */
(function () {
    'use strict';
    var cep = !!window.__adobe_cep__, config = null;
    var nodeRequire = cep && (window.cep_node ? window.cep_node.require : window.require);
    var fs = cep ? nodeRequire('fs') : null;
    var path = cep ? nodeRequire('path') : null;
    var process = cep ? nodeRequire('process') : null;
    function connectionPath() {
        return path.join(process.env.BEAUTY_STUDIO_DATA || path.join(process.env.LOCALAPPDATA, 'BeautyStudioAI'), 'connection.json');
    }
    function readConnection() {
        if (cep) {
            config = JSON.parse(fs.readFileSync(connectionPath(), 'utf8'));
        } else {
            var token = window.location.hash.slice(1);
            if (!token && config) { return config; }
            if (!token) { throw new Error('Откройте веб-прототип через scripts\\Open-Preview.ps1.'); }
            config = {port: Number(window.location.port), token: decodeURIComponent(token)};
            window.history.replaceState(null, '', window.location.pathname);
        }
        return config;
    }
    function request(method, route, data, binary) {
        if (!config) { return Promise.reject(new Error('Сначала подключите локальный сервис.')); }
        var headers = {Authorization: 'Bearer ' + config.token};
        var body = data;
        if (data && !(data instanceof Blob)) {
            body = JSON.stringify(data);
            headers['Content-Type'] = 'application/json';
        }
        if (!cep) {
            return fetch(route, {method: method, headers: headers, body: body}).then(function (response) {
                if (!response.ok) {
                    return response.json().then(function (error) { throw new Error(typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail)); });
                }
                return binary ? response.blob() : response.json();
            });
        }
        return new Promise(function (resolve, reject) {
            var http = nodeRequire('http');
            if (body) { headers['Content-Length'] = nodeRequire('buffer').Buffer.byteLength(body); }
            var req = http.request({hostname: '127.0.0.1', port: config.port, path: route,
                method: method, headers: headers}, function (response) {
                var chunks = [];
                response.on('data', function (chunk) { chunks.push(chunk); });
                response.on('end', function () {
                    try {
                        var buffer = nodeRequire('buffer').Buffer.concat(chunks);
                        if (response.statusCode >= 400) {
                            var error = JSON.parse(buffer.toString('utf8'));
                            throw new Error(typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail));
                        }
                        resolve(binary ? new Blob([new Uint8Array(buffer)], {type: 'image/png'}) : JSON.parse(buffer.toString('utf8')));
                    } catch (error) { reject(error); }
                });
            });
            req.setTimeout(15000, function () { req.destroy(new Error('Локальный сервис не отвечает.')); });
            req.on('error', reject);
            if (body) { req.write(body); }
            req.end();
        });
    }
    function host(method, args) {
        return new Promise(function (resolve, reject) {
            if (!cep) { reject(new Error('Эта команда доступна внутри Photoshop.')); return; }
            var extensionPath = decodeURI(window.__adobe_cep__.getSystemPath('extension')).replace(/^file:\/\//, '');
            if (/^\/[A-Za-z]:/.test(extensionPath)) { extensionPath = extensionPath.slice(1); }
            var hostPath = path.join(extensionPath, 'jsx', 'host.jsx').replace(/\\/g, '/');
            var script = '$.evalFile(new File(' + JSON.stringify(hostPath) + ')); BSAI.dispatch(' + JSON.stringify(method) + ',' + JSON.stringify(args || {}) + ')';
            script = script.replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
            window.__adobe_cep__.evalScript(script, function (answer) {
                try {
                    var result = JSON.parse(answer);
                    if (!result.ok) { throw new Error(result.error); }
                    resolve(result.value);
                } catch (error) { reject(error); }
            });
        });
    }
    async function connect() {
        try { readConnection(); return await request('GET', '/v1/health'); }
        catch (error) {
            if (!cep) { throw error; }
            var extensionPath = decodeURI(window.__adobe_cep__.getSystemPath('extension')).replace(/^file:\/\//, '');
            if (/^\/[A-Za-z]:/.test(extensionPath)) { extensionPath = extensionPath.slice(1); }
            var installed = JSON.parse(fs.readFileSync(path.join(extensionPath, 'installed-config.json'), 'utf8').replace(/^\uFEFF/, ''));
            var python = path.join(installed.root, '.runtime', 'python', 'python.exe');
            if (!fs.existsSync(python)) { throw new Error('Запустите scripts\\Setup.ps1 из папки проекта.'); }
            var home = path.dirname(connectionPath());
            if (!fs.existsSync(home)) { fs.mkdirSync(home, {recursive: true}); }
            var log = fs.openSync(path.join(home, 'service.log'), 'a');
            var env = Object.assign({}, process.env, {PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8'});
            var child = nodeRequire('child_process').spawn(python, ['-m', 'beautystudio', 'serve'],
                {cwd: installed.root, detached: true, windowsHide: true, stdio: ['ignore', log, log], env: env});
            child.unref(); fs.closeSync(log);
            for (var i = 0; i < 30; i++) {
                await new Promise(function (resolve) { setTimeout(resolve, 500); });
                try { readConnection(); return await request('GET', '/v1/health'); } catch (ignored) {}
            }
            throw new Error('Не удалось запустить сервис. Откройте %LOCALAPPDATA%\\BeautyStudioAI\\service.log.');
        }
    }
    async function imageFor(job, filename) {
        var blob = await request('GET', '/v1/jobs/' + job + '/files/' + filename, null, true);
        return new Promise(function (resolve, reject) {
            var url = URL.createObjectURL(blob), image = new Image();
            image.onload = function () { URL.revokeObjectURL(url); resolve(image); };
            image.onerror = function () { URL.revokeObjectURL(url); reject(new Error('Не удалось прочитать предпросмотр.')); };
            image.src = url;
        });
    }
    async function download(job, filename) {
        var blob = await request('GET', '/v1/jobs/' + job + '/files/' + filename, null, true);
        var a = document.createElement('a'), url = URL.createObjectURL(blob);
        a.href = url; a.download = 'beauty-studio-' + filename; a.click();
        setTimeout(function () { URL.revokeObjectURL(url); }, 10000);
    }
    window.BeautyBridge = {cep: cep, request: request, host: host, connect: connect, imageFor: imageFor, download: download};
}());
