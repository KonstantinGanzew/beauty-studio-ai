"""Run the existing file-preservation/recovery contracts against the 0.44 helper."""
import json
from pathlib import Path

import pytest

from tests import test_installer_panel_boundaries as boundaries
from tests import test_installer_panel_recovery as recovery
from tests import test_windows_installer as old

SCRIPT = Path(__file__).resolve().parents[1] / 'packaging/windows/044/Installer.ps1'
pytestmark = old.pytestmark
CASES = [('old', name, kwargs) for name, kwargs in recovery.CASES]
CASES += [('recovery', name, {}) for name in (
    'test_unchanged_locked_previous_file_is_not_overwritten',
    'test_retry_after_atomic_panel_replacement_fails',
    'test_retry_after_completion_record_is_locked',
    'test_modified_previous_only_file_is_preserved_before_any_restore',
    'test_payload_retry_does_not_repeat_completed_panel_restore')]
CASES += [('recovery', 'test_recovery_refuses_new_conflicts_without_further_panel_changes', {'change': value})
          for value in ('backup', 'restored_file', 'foreign_config', 'journal_root')]
CASES += [('boundaries', name, {}) for name in (
    'test_no_previous_panel_removes_only_known_installed_files',
    'test_previous_panel_path_cannot_escape_panel_root')]


@pytest.fixture(autouse=True)
def use_044(monkeypatch):
    original_package, original_helper = old.package, old.package_with_helper
    original_fixture, original_invoke = recovery.fixture, recovery.invoke

    def update_manifest(root):
        path = root / '.installer/payload.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        manifest.update(version='0.44.0', revision=1)
        path.write_text(json.dumps(manifest), encoding='utf-8')
        owner_path = root / '.installer/installed.json'
        if owner_path.exists():
            owner = json.loads(owner_path.read_text(encoding='utf-8'))
            owner['manifest_sha256'] = old.sha(path)
            owner_path.write_text(json.dumps(owner), encoding='utf-8')
        return manifest

    def package(root):
        original_package(root)
        return update_manifest(root)

    def package_with_helper(root):
        helper = original_helper(root)
        update_manifest(root)
        return helper

    def fixture(base):
        result = original_fixture(base, script=SCRIPT)
        update_manifest(result[0])
        return result

    def invoke(app, env):
        return original_invoke(app, env, script=SCRIPT)

    monkeypatch.setattr(old, 'SCRIPT', SCRIPT)
    monkeypatch.setattr(old, 'package', package)
    monkeypatch.setattr(old, 'package_with_helper', package_with_helper)
    for module in (recovery, boundaries):
        monkeypatch.setattr(module, 'fixture', fixture)
        monkeypatch.setattr(module, 'invoke', invoke)


@pytest.mark.parametrize('module,name,kwargs', CASES)
def test_044_preservation_and_retry_contracts(tmp_path, module, name, kwargs):
    getattr({'old': old, 'recovery': recovery, 'boundaries': boundaries}[module], name)(tmp_path, **kwargs)
