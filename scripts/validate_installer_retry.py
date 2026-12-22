"""Real EXE: two induced failures, retry, and preservation of foreign data."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import winreg

from tests.test_windows_installer import deny_delete

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.artifacts/windows-installer-r2-lifecycle-v1'
APP = OUT / 'Installed application'
EXE = ROOT / 'dist/BeautyStudioAI-0.43.0-Setup-r2.exe'
PANEL = Path(os.environ['APPDATA']) / 'Adobe/CEP/extensions/com.beautystudio.ai'
DATA = Path(os.environ['LOCALAPPDATA']) / 'BeautyStudioAI'
KEY = r'Software\Microsoft\Windows\CurrentVersion\Uninstall\BeautyStudioAI-0.43.0'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def registered():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return winreg.QueryValueEx(key, 'InstallLocation')[0]
    except FileNotFoundError:
        return None


def panel_snapshot():
    return {p.relative_to(PANEL).as_posix(): sha(p) for p in PANEL.rglob('*') if p.is_file()}


def run_uninstaller(path):
    # Documented NSIS _?= keeps this exact process observable until completion.
    return subprocess.run(f'"{path}" /S _?={APP}', creationflags=subprocess.CREATE_NO_WINDOW).returncode


OUT.mkdir(exist_ok=False)
assert registered() is None
before_panel, before_connection = panel_snapshot(), sha(DATA / 'connection.json')
report = {'installer_sha256': sha(EXE), 'panel_selected': False, 'before_panel': before_panel,
          'mode': 'Actual NSIS EXE, /S /NOPANEL; uninstaller _?= preserves observable process exit.'}
external_uninstaller = OUT / 'retry-uninstall.exe'
try:
    start = time.monotonic()
    installed = subprocess.run(f'"{EXE}" /S /NOPANEL /D={APP}', creationflags=subprocess.CREATE_NO_WINDOW)
    assert installed.returncode == 0
    assert registered() == str(APP)
    owner = json.loads((APP / '.installer/installed.json').read_text(encoding='utf-8-sig'))
    assert owner['state'] == 'ready' and owner['panel_installed'] is False
    manifest = json.loads((APP / '.installer/payload.json').read_text(encoding='utf-8'))
    assert manifest['revision'] == 2
    for row in manifest['files']:
        assert sha(APP / row['path']) == row['sha256'], row['path']
    report.update(installed_files_verified=len(manifest['files']), install_seconds=time.monotonic() - start)
    print(json.dumps({'stage': 'installed', 'verified_files': len(manifest['files'])}), flush=True)
    shutil.copyfile(APP / 'Uninstall.exe', external_uninstaller)
    assert sha(external_uninstaller) == sha(APP / 'Uninstall.exe')
    report['uninstaller_sha256'] = sha(external_uninstaller)
    (APP / 'user-photo.psd').write_bytes(b'user image preservation sentinel')
    (APP / 'README.md').write_bytes(b'user changed installed documentation')
    with deny_delete(APP / 'scripts/Start-Service.ps1'):
        first = run_uninstaller(APP / 'Uninstall.exe')
        assert first != 0
        assert not (APP / '.installer/Installer.ps1').exists()
        assert (APP / 'scripts/Start-Service.ps1').exists()
        assert (APP / '.installer/payload.json').exists()
        assert (APP / '.installer/installed.json').exists()
        assert registered() == str(APP)
    report['locked_payload_failure'] = {'exit_code': first, 'installed_helper_removed': True,
                                       'uninstaller_and_metadata_retained': True}
    print(json.dumps({'stage': 'payload-lock-failure-confirmed'}), flush=True)
    with deny_delete(APP / '.installer/installed.json'):
        second = run_uninstaller(external_uninstaller)
        assert second != 0
        assert not (APP / '.installer/payload.json').exists()
        assert (APP / '.installer/installed.json').exists()
        assert (APP / '.installer/uninstall-state.json').exists()
        assert registered() == str(APP)
    report['partial_metadata_failure'] = {'exit_code': second, 'manifest_removed': True,
                                         'owner_and_recovery_record_retained': True}
    print(json.dumps({'stage': 'metadata-lock-failure-confirmed'}), flush=True)
    third = run_uninstaller(external_uninstaller)
    assert third == 0
    assert registered() is None
    assert not (APP / 'Uninstall.exe').exists()
    assert not (APP / '.installer').exists()
    assert (APP / 'user-photo.psd').read_bytes() == b'user image preservation sentinel'
    assert (APP / 'README.md').read_bytes() == b'user changed installed documentation'
    report.update(retry_after_both_failures_passed=True, final_exit_code=third,
                  user_file_preserved=True, modified_installed_file_preserved=True,
                  metadata_removed=True, uninstall_registration_removed=True)
finally:
    if registered() == str(APP) and external_uninstaller.exists():
        report['cleanup_exit_code'] = run_uninstaller(external_uninstaller)
    report['existing_panel_unchanged'] = panel_snapshot() == before_panel
    report['existing_service_connection_unchanged'] = sha(DATA / 'connection.json') == before_connection
    (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
assert report['existing_panel_unchanged'] and report['existing_service_connection_unchanged']
report.update(completed=True, photoshop_2021_runtime_verified=False, fresh_vm_tested=False,
              installer_gui_visually_reviewed=False, model_inference_repeated=False)
(OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({'completed': True, 'retry_after_both_failures_passed': True,
                  'user_file_preserved': True, 'modified_installed_file_preserved': True}), flush=True)
