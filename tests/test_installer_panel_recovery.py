"""Real Windows file-sharing failures, isolated CEP paths, no registry changes."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from tests import test_windows_installer as old

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'packaging/windows/r3/Installer.ps1'
pytestmark = old.pytestmark


def fixture(base, script=SCRIPT):
    app = base / 'application'
    metadata = app / '.installer'
    panel = base / 'roaming/Adobe/CEP/extensions/com.beautystudio.ai'
    metadata.mkdir(parents=True)
    panel.mkdir(parents=True)
    previous = {'a-blocked-old.txt': b'previous custom file', 'a.js': b'previous A', 'b.js': b'previous B',
                'installed-config.json': json.dumps({'root': str(base / 'previous installation')}).encode()}
    installed = {'a.js': b'installed A', 'b.js': b'installed B'}
    rows = []
    helper = metadata / 'Installer.ps1'
    shutil.copyfile(script, helper)
    rows.append({'path': '.installer/Installer.ps1', 'bytes': helper.stat().st_size, 'sha256': old.sha(helper)})
    for name, value in installed.items():
        path = app / 'extension' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value)
        rows.append({'path': 'extension/' + name, 'bytes': len(value), 'sha256': old.sha(path)})
    manifest_path = metadata / 'payload.json'
    manifest_path.write_text(json.dumps({'product': 'BEAUTY STUDIO AI', 'version': '0.43.0', 'revision': 2,
                                         'files': rows}), encoding='utf-8')
    backups = []
    for name, value in previous.items():
        path = metadata / 'previous-panel' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value)
        (panel / name).write_bytes(value)
        backups.append({'path': name, 'sha256': old.sha(path)})
    for name, value in installed.items():
        (panel / name).write_bytes(value)
    (panel / 'installed-config.json').write_text(json.dumps({'root': str(app)}), encoding='utf-8')
    (panel / 'user-photo.psd').write_bytes(b'unknown user photo')
    owner = {'product': 'BEAUTY STUDIO AI', 'root': str(app), 'manifest_sha256': old.sha(manifest_path),
             'panel_installed': True, 'previous_panel': backups, 'registry_states': [],
             'registry_backup_existed': False, 'created_registry_backup_sha256': None, 'state': 'ready'}
    (metadata / 'installed.json').write_text(json.dumps(owner), encoding='utf-8')
    env = {**os.environ, 'APPDATA': str(base / 'roaming'), 'LOCALAPPDATA': str(base / 'local')}
    return app, panel, env, previous


def invoke(app, env, script=SCRIPT):
    return subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                           '-File', str(script), '-Action', 'Unregister', '-Root', str(app)],
                          env=env, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)


def snapshot(panel):
    return {path.relative_to(panel).as_posix(): old.sha(path) for path in panel.rglob('*') if path.is_file()}


def assert_restored(panel, previous):
    for name, value in previous.items():
        assert (panel / name).read_bytes() == value
    assert (panel / 'user-photo.psd').read_bytes() == b'unknown user photo'


def test_unchanged_locked_previous_file_is_not_overwritten(tmp_path):
    app, panel, env, previous = fixture(tmp_path)
    with old.deny_delete(panel / 'a-blocked-old.txt'):
        result = invoke(app, env)
    assert result.returncode == 0, result.stderr
    assert_restored(panel, previous)


def test_retry_after_atomic_panel_replacement_fails(tmp_path):
    app, panel, env, previous = fixture(tmp_path)
    with old.deny_delete(panel / 'b.js'):
        result = invoke(app, env)
        assert result.returncode != 0
        assert (panel / 'a.js').read_bytes() == b'previous A'
        assert (panel / 'b.js').read_bytes() == b'installed B'
        assert json.loads((panel / 'installed-config.json').read_text())['root'] == str(app)
        assert (app / '.installer/panel-restore.json').is_file()
    result = invoke(app, env)
    assert result.returncode == 0, result.stderr
    assert_restored(panel, previous)
    assert not (app / '.installer/installed.json').exists()


def test_retry_after_completion_record_is_locked(tmp_path):
    app, panel, env, previous = fixture(tmp_path)
    with old.deny_delete(panel / 'b.js'):
        assert invoke(app, env).returncode != 0
    record = app / '.installer/panel-restore.json'
    with old.deny_delete(record):
        assert invoke(app, env).returncode != 0
        assert_restored(panel, previous)
        assert json.loads(record.read_text(encoding='utf-8-sig'))['phase'] == 'pending'
    result = invoke(app, env)
    assert result.returncode == 0, result.stderr
    assert_restored(panel, previous)


@pytest.mark.parametrize('change', ['backup', 'restored_file', 'foreign_config', 'journal_root'])
def test_recovery_refuses_new_conflicts_without_further_panel_changes(tmp_path, change):
    app, panel, env, _ = fixture(tmp_path)
    with old.deny_delete(panel / 'b.js'):
        assert invoke(app, env).returncode != 0
    if change == 'backup':
        (app / '.installer/previous-panel/b.js').write_bytes(b'changed backup')
    elif change == 'restored_file':
        (panel / 'a.js').write_bytes(b'user edited restored file')
    elif change == 'foreign_config':
        (panel / 'installed-config.json').write_text(json.dumps({'root': 'C:/different installation'}))
    else:
        path = app / '.installer/panel-restore.json'
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        value['root'] = str(tmp_path / 'outside')
        path.write_text(json.dumps(value), encoding='utf-8')
    before = snapshot(panel)
    assert invoke(app, env).returncode != 0
    assert snapshot(panel) == before
    assert (app / '.installer/installed.json').is_file()


def test_modified_previous_only_file_is_preserved_before_any_restore(tmp_path):
    app, panel, env, _ = fixture(tmp_path)
    (panel / 'a-blocked-old.txt').write_bytes(b'user changed previous custom file')
    before = snapshot(panel)
    assert invoke(app, env).returncode != 0
    assert snapshot(panel) == before


def test_payload_retry_does_not_repeat_completed_panel_restore(tmp_path):
    app, panel, env, previous = fixture(tmp_path)
    with old.deny_delete(app / 'extension/b.js'):
        assert invoke(app, env).returncode != 0
        assert_restored(panel, previous)
    (panel / 'a.js').write_bytes(b'user edited after completed restore')
    before = snapshot(panel)
    result = invoke(app, env)
    assert result.returncode == 0, result.stderr
    assert snapshot(panel) == before


CASES = [
    ('test_empty_target_and_existing_user_directory', {}),
    ('test_unregister_preserves_unknown_and_modified_files', {'modified': False}),
    ('test_unregister_preserves_unknown_and_modified_files', {'modified': True}),
    ('test_corrupt_payload_never_registers', {}),
    ('test_changed_inventory_blocks_uninstall_without_deleting', {}),
    ('test_parent_traversal_and_moved_owner_refused', {}),
    ('test_directory_junction_refused_without_touching_target', {}),
    *[('test_retry_after_locked_payload_or_partial_metadata_cleanup', {'locked': path})
      for path in ('owned.txt', '.installer/payload.json', '.installer/installed.json')],
    *[('test_recovery_rejects_changed_metadata_and_paths', {'tamper': value})
      for value in ('outside_path', 'metadata_bytes')]]


@pytest.mark.parametrize('name,kwargs', CASES)
def test_previous_installer_regressions(tmp_path, monkeypatch, name, kwargs):
    monkeypatch.setattr(old, 'SCRIPT', SCRIPT)
    getattr(old, name)(tmp_path, **kwargs)
