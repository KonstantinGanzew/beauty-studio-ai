"""Exercise the 0.44 EXE with isolated CEP files and actual Windows sharing failures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import winreg

from beautystudio.model_store import ROOT, digest
from tests.test_windows_installer import deny_delete

OUT = ROOT / '.artifacts/windows-installer-044-lifecycle-v1'
APP = OUT / 'Installed application'
EXE = ROOT / 'dist/BeautyStudioAI-0.44.0-Setup-r1.exe'
REAL_PANEL = Path(os.environ['APPDATA']) / 'Adobe/CEP/extensions/com.beautystudio.ai'
REAL_CONNECTION = Path(os.environ['LOCALAPPDATA']) / 'BeautyStudioAI/connection.json'
PANEL = OUT / 'roaming/Adobe/CEP/extensions/com.beautystudio.ai'
KEY = r'Software\Microsoft\Windows\CurrentVersion\Uninstall\BeautyStudioAI-0.44.0'


def registered():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return winreg.QueryValueEx(key, 'InstallLocation')[0]
    except FileNotFoundError:
        return None


def snapshot(folder):
    return {path.relative_to(folder).as_posix(): digest(path) for path in folder.rglob('*') if path.is_file()}


def registry_states():
    result = {}
    for version in ('10', '11', '12'):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Software\\Adobe\\CSXS.' + version) as key:
                result[version] = list(winreg.QueryValueEx(key, 'PlayerDebugMode'))
        except FileNotFoundError:
            result[version] = None
    return result


def run_uninstaller(path, app, env):
    return subprocess.run(f'"{path}" /S _?={app}', env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


def main():
    assert registered() is None
    OUT.mkdir(exist_ok=False)
    PANEL.mkdir(parents=True)
    env = {**os.environ, 'APPDATA': str(OUT / 'roaming'), 'LOCALAPPDATA': str(OUT / 'local')}
    original_panel, original_connection, original_registry = snapshot(REAL_PANEL), digest(REAL_CONNECTION), registry_states()
    for source in (ROOT / 'extension').rglob('*'):
        if source.is_file():
            target = PANEL / source.relative_to(ROOT / 'extension')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'Previous panel fixture: ' + target.name.encode('utf-8'))
    (PANEL / 'a-custom.txt').write_bytes(b'previous custom file')
    (PANEL / 'installed-config.json').write_text(json.dumps({'root': str(OUT / 'Previous installation')}), encoding='utf-8')
    previous = snapshot(PANEL)
    report = {'installer_sha256': digest(EXE), 'isolated_cep_fixture': True,
              'actual_photoshop_used': False, 'previous_panel': previous}
    uninstaller = OUT / 'retry-uninstall.exe'
    active_app = APP
    try:
        started = time.monotonic()
        installed = subprocess.run(f'"{EXE}" /S /D={APP}', env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        assert installed.returncode == 0 and registered() == str(APP)
        owner = json.loads((APP / '.installer/installed.json').read_text(encoding='utf-8-sig'))
        assert owner['panel_installed'] and owner['state'] == 'ready'
        assert len(owner['previous_panel']) == len(previous)
        assert json.loads((PANEL / 'installed-config.json').read_text(encoding='utf-8-sig'))['root'] == str(APP)
        manifest = json.loads((APP / '.installer/payload.json').read_text(encoding='utf-8'))
        assert manifest['revision'] == 1 and manifest['version'] == '0.44.0'
        for row in manifest['files']:
            assert digest(APP / row['path']) == row['sha256'], row['path']
        report.update(installed_files_verified=len(manifest['files']), install_seconds=time.monotonic() - started)
        with (OUT / 'installed-runtime-check.log').open('xb') as log:
            subprocess.run([str(APP / '.runtime/python/python.exe'), '-m', 'scripts.validate_isolated_inference',
                            '--portrait', str(ROOT / '.artifacts/astronaut.png'),
                            '--output', str(OUT / 'isolated-runtime')], cwd=APP, env=env,
                           stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
        runtime = json.loads((OUT / 'isolated-runtime/report.json').read_text(encoding='utf-8'))
        assert runtime['version'] == '0.44.0' and runtime['final_health']['inference_isolated']
        assert runtime['child_exit_codes'] == [91, 0] and runtime['service_exit_code'] == 0
        report['installed_runtime'] = runtime
        print(json.dumps({'stage': 'installed-ai-runtime-passed', 'jobs': len(runtime['records'])}), flush=True)
        shutil.copyfile(APP / 'Uninstall.exe', uninstaller)
        report['uninstaller_sha256'] = digest(uninstaller)
        assert report['uninstaller_sha256'] == digest(APP / 'Uninstall.exe')
        (PANEL / 'user-photo.psd').write_bytes(b'unknown panel user photo')
        (APP / 'user-photo.psd').write_bytes(b'unknown application user photo')
        (APP / 'README.md').write_bytes(b'user modified documentation')
        installed_index = digest(PANEL / 'index.html')
        print(json.dumps({'stage': 'installed', 'verified_files': len(manifest['files'])}), flush=True)
        with deny_delete(PANEL / 'index.html'):
            first = run_uninstaller(uninstaller, APP, env)
            assert first != 0
            assert digest(PANEL / 'index.html') == installed_index
            assert digest(PANEL / 'css/panel.css') == previous['css/panel.css']
            assert json.loads((PANEL / 'installed-config.json').read_text(encoding='utf-8-sig'))['root'] == str(APP)
            assert (APP / '.installer/previous-panel/index.html').is_file()
        report['locked_panel_failure'] = {'exit_code': first, 'earlier_file_restored': True,
                                          'locked_file_unchanged': True, 'owner_and_backups_retained': True}
        print(json.dumps({'stage': 'panel-lock-confirmed'}), flush=True)
        record = APP / '.installer/panel-restore.json'
        with deny_delete(record):
            second = run_uninstaller(uninstaller, APP, env)
            assert second != 0
            assert json.loads(record.read_text(encoding='utf-8-sig'))['phase'] == 'pending'
            for name, checksum in previous.items():
                assert digest(PANEL / name) == checksum
        report['locked_completion_record'] = {'exit_code': second, 'all_previous_panel_files_restored': True,
                                              'pending_state_retained': True}
        print(json.dumps({'stage': 'completion-record-lock-confirmed'}), flush=True)
        third = run_uninstaller(uninstaller, APP, env)
        assert third == 0 and registered() is None
        assert not (APP / '.installer').exists() and not (APP / 'Uninstall.exe').exists()
        assert (APP / 'user-photo.psd').read_bytes() == b'unknown application user photo'
        assert (APP / 'README.md').read_bytes() == b'user modified documentation'
        assert (PANEL / 'user-photo.psd').read_bytes() == b'unknown panel user photo'
        for name, checksum in previous.items():
            assert digest(PANEL / name) == checksum
        assert registry_states() == original_registry
        assert not (OUT / 'local/BeautyStudioAI/panel-registry-backup.json').exists()
        report.update(retry_exit_code=third, previous_panel_restored=True, registry_values_restored=True,
                      unknown_and_modified_files_preserved=True, installation_metadata_removed=True)
        print(json.dumps({'stage': 'panel-recovery-completed'}), flush=True)
        # Also exercise the optional /NOPANEL route through the revised NSIS cleanup.
        active_app = OUT / 'Without panel'
        before_no_panel = snapshot(PANEL)
        result = subprocess.run(f'"{EXE}" /S /NOPANEL /D={active_app}', env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        assert result.returncode == 0 and registered() == str(active_app)
        owner = json.loads((active_app / '.installer/installed.json').read_text(encoding='utf-8-sig'))
        assert owner['panel_installed'] is False
        shutil.copyfile(active_app / 'Uninstall.exe', OUT / 'without-panel-uninstall.exe')
        uninstaller = OUT / 'without-panel-uninstall.exe'
        result = run_uninstaller(uninstaller, active_app, env)
        assert result == 0 and registered() is None
        assert not active_app.exists()
        assert snapshot(PANEL) == before_no_panel and registry_states() == original_registry
        report['without_panel_lifecycle_passed'] = True
    finally:
        if registered() == str(active_app) and uninstaller.exists():
            report['cleanup_exit_code'] = run_uninstaller(uninstaller, active_app, env)
        report['actual_user_panel_unchanged'] = snapshot(REAL_PANEL) == original_panel
        report['actual_service_connection_unchanged'] = digest(REAL_CONNECTION) == original_connection
        report['registry_values_restored_at_end'] = registry_states() == original_registry
        (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['actual_user_panel_unchanged'] and report['actual_service_connection_unchanged']
    assert report['registry_values_restored_at_end'] and report['without_panel_lifecycle_passed']
    report.update(completed=True, photoshop_2021_runtime_verified=False, fresh_vm_tested=False,
                  installer_gui_visually_reviewed=False, model_inference_repeated=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'completed': True, 'panel_retry_passed': True, 'without_panel_passed': True}), flush=True)


if __name__ == '__main__':
    main()
