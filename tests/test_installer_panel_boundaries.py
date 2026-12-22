"""Additional new-install and previous-inventory boundary cases for r3."""
import json

from tests.test_installer_panel_recovery import fixture, invoke, snapshot
from tests.test_windows_installer import pytestmark  # noqa: F401


def test_no_previous_panel_removes_only_known_installed_files(tmp_path):
    app, panel, env, _ = fixture(tmp_path)
    owner_path = app / '.installer/installed.json'
    owner = json.loads(owner_path.read_text(encoding='utf-8'))
    owner['previous_panel'] = []
    owner_path.write_text(json.dumps(owner), encoding='utf-8')
    result = invoke(app, env)
    assert result.returncode == 0, result.stderr
    assert not (panel / 'a.js').exists() and not (panel / 'b.js').exists()
    assert not (panel / 'installed-config.json').exists()
    assert (panel / 'user-photo.psd').read_bytes() == b'unknown user photo'
    assert (panel / 'a-blocked-old.txt').read_bytes() == b'previous custom file'


def test_previous_panel_path_cannot_escape_panel_root(tmp_path):
    app, panel, env, _ = fixture(tmp_path)
    outside = panel.parent / 'outside-photo.psd'
    outside.write_bytes(b'outside user photo')
    owner_path = app / '.installer/installed.json'
    owner = json.loads(owner_path.read_text(encoding='utf-8'))
    owner['previous_panel'][0]['path'] = '../outside-photo.psd'
    owner_path.write_text(json.dumps(owner), encoding='utf-8')
    before = snapshot(panel)
    assert invoke(app, env).returncode != 0
    assert snapshot(panel) == before
    assert outside.read_bytes() == b'outside user photo'
