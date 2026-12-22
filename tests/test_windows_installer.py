"""Exercise the real PowerShell installer with isolated files and no CEP mutation."""
import hashlib
import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import shutil

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "packaging/windows/Installer.ps1"
pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell installer")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(action, root):
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-File", str(SCRIPT), "-Action", action, "-Root", str(root), "-SkipPanel"],
                          capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)


def package(root):
    (root / ".installer").mkdir(parents=True)
    (root / "owned.txt").write_bytes(b"packaged bytes")
    manifest = {"product": "BEAUTY STUDIO AI", "version": "0.43.0", "revision": 1,
                "files": [{"path": "owned.txt", "bytes": 14, "sha256": sha(root / "owned.txt")}]}
    (root / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_empty_target_and_existing_user_directory(tmp_path):
    assert command("CheckTarget", tmp_path / "new application").returncode == 0
    photo = tmp_path / "user-photo.png"
    photo.write_bytes(b"user pixels")
    assert command("CheckTarget", tmp_path).returncode != 0
    assert photo.read_bytes() == b"user pixels"


@pytest.mark.parametrize("modified", [False, True])
def test_unregister_preserves_unknown_and_modified_files(tmp_path, modified):
    root = tmp_path / "application"
    package(root)
    result = command("Register", root)
    assert result.returncode == 0, result.stderr
    (root / "photo.psd").write_bytes(b"private user document")
    if modified:
        (root / "owned.txt").write_bytes(b"user edited source")
    result = command("Unregister", root)
    assert result.returncode == 0, result.stderr
    assert (root / "photo.psd").read_bytes() == b"private user document"
    assert (root / "owned.txt").exists() == modified
    assert not (root / ".installer/installed.json").exists()


def test_corrupt_payload_never_registers(tmp_path):
    package(tmp_path)
    (tmp_path / "owned.txt").write_bytes(b"corrupt")
    assert command("Register", tmp_path).returncode != 0
    assert not (tmp_path / ".installer/installed.json").exists()


def test_changed_inventory_blocks_uninstall_without_deleting(tmp_path):
    manifest = package(tmp_path)
    assert command("Register", tmp_path).returncode == 0
    manifest["files"] = []
    (tmp_path / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert command("Unregister", tmp_path).returncode != 0
    assert (tmp_path / "owned.txt").read_bytes() == b"packaged bytes"


def test_parent_traversal_and_moved_owner_refused(tmp_path):
    root = tmp_path / "application"
    manifest = package(root)
    sibling = tmp_path / "outside.txt"
    sibling.write_bytes(b"packaged bytes")
    manifest["files"][0]["path"] = "../outside.txt"
    (root / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert command("Register", root).returncode != 0
    manifest["files"][0]["path"] = "owned.txt"
    (root / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert command("Register", root).returncode == 0
    owner_path = root / ".installer/installed.json"
    owner = json.loads(owner_path.read_text(encoding="utf-8-sig"))
    owner["root"] = str(tmp_path / "other-installation")
    owner_path.write_text(json.dumps(owner), encoding="utf-8")
    assert command("Unregister", root).returncode != 0
    assert sibling.read_bytes() == b"packaged bytes" and (root / "owned.txt").exists()


def test_directory_junction_refused_without_touching_target(tmp_path):
    root = tmp_path / "application"
    manifest = package(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "photo.psd").write_bytes(b"outside user image")
    # Native PowerShell creates a directory junction without administrator access.
    subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                    "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:BS_TEST_LINK -Target $env:BS_TEST_TARGET | Out-Null"],
                   env={**os.environ, "BS_TEST_LINK": str(root / "linked"), "BS_TEST_TARGET": str(outside)}, capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    try:
        manifest["files"][0].update(path="linked/photo.psd", bytes=18, sha256=sha(outside / "photo.psd"))
        (root / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
        assert command("Register", root).returncode != 0
        assert (outside / "photo.psd").read_bytes() == b"outside user image"
    finally:
        # os.rmdir removes the junction itself; it never recursively deletes its target.
        (root / "linked").rmdir()


@contextmanager
def deny_delete(path):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # Other processes may hash/read the file, but cannot write or delete it.
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    try:
        yield
    finally:
        assert kernel.CloseHandle(handle)


def package_with_helper(root):
    manifest = package(root)
    helper = root / ".installer/Installer.ps1"
    shutil.copyfile(SCRIPT, helper)
    manifest["revision"] = 2
    manifest["files"].insert(0, {"path": ".installer/Installer.ps1", "bytes": helper.stat().st_size, "sha256": sha(helper)})
    (root / ".installer/payload.json").write_text(json.dumps(manifest), encoding="utf-8")
    return helper


@pytest.mark.parametrize("locked", ["owned.txt", ".installer/payload.json", ".installer/installed.json"])
def test_retry_after_locked_payload_or_partial_metadata_cleanup(tmp_path, locked):
    helper = package_with_helper(tmp_path)
    assert command("Register", tmp_path).returncode == 0
    sentinel = tmp_path / "user-photo.psd"
    sentinel.write_bytes(b"user pixels")
    with deny_delete(tmp_path / locked):
        failed = command("Unregister", tmp_path)
        assert failed.returncode != 0
        assert not helper.exists(), "Reproduce the installed helper being removed before the failure."
        assert (tmp_path / locked).is_file()
        if locked.endswith("installed.json"):
            assert not (tmp_path / ".installer/payload.json").exists()
        if locked.startswith(".installer/"):
            assert (tmp_path / ".installer/uninstall-state.json").is_file()
    # The executable's embedded helper is independent of the installed payload.
    recovered = command("Unregister", tmp_path)
    assert recovered.returncode == 0, recovered.stderr
    assert not (tmp_path / "owned.txt").exists()
    assert not (tmp_path / ".installer/payload.json").exists()
    assert not (tmp_path / ".installer/installed.json").exists()
    assert sentinel.read_bytes() == b"user pixels"
    assert command("Unregister", tmp_path).returncode == 0


@pytest.mark.parametrize("tamper", ["outside_path", "metadata_bytes"])
def test_recovery_rejects_changed_metadata_and_paths(tmp_path, tamper):
    root = tmp_path / "application"
    package_with_helper(root)
    assert command("Register", root).returncode == 0
    manifest_file = root / ".installer/payload.json"
    owner_file = root / ".installer/installed.json"
    with deny_delete(manifest_file):
        assert command("Unregister", root).returncode != 0
    outside = tmp_path / "user-photo.psd"
    outside.write_bytes(b"outside pixels")
    if tamper == "outside_path":
        record = root / ".installer/uninstall-state.json"
        state = json.loads(record.read_text(encoding="utf-8-sig"))
        state["files"][0] = {"path": "../user-photo.psd", "sha256": sha(outside)}
        record.write_text(json.dumps(state), encoding="utf-8")
    else:
        owner_file.write_bytes(b"modified owner metadata")
    before_manifest, before_owner = manifest_file.read_bytes(), owner_file.read_bytes()
    assert command("Unregister", root).returncode != 0
    assert manifest_file.read_bytes() == before_manifest
    assert owner_file.read_bytes() == before_owner
    assert outside.read_bytes() == b"outside pixels"
