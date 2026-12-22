"""Build an offline per-user Windows installer from the frozen 0.44.0 source release.

Run prepare, then compile. The build directory must be new; no existing release is overwritten.
Only the published source ZIP, a fresh Python runtime, pinned base models, and installer
sources are included. Local research data, optional weights and connection tokens are excluded.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.44.0"
REVISION = 1
SOURCE_SHA = "8a81612c65745f1d72c149dd6ad28421aa1c5d03a14d4adfdd0d15a8b2628083"
PYTHON_SHA = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
NSIS_SHA = "ba63dffc4410ee89193e1cb5a41989991bd77c61068da17e3156d136b7b0b3d8"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def prepare(folder):
    source = ROOT / f"dist/BeautyStudioAI-{VERSION}-source.zip"
    python_zip = ROOT / ".runtime/python.zip"
    assert sha(source) == SOURCE_SHA and sha(python_zip) == PYTHON_SHA
    folder.mkdir(parents=True, exist_ok=False)
    app = folder / "application"
    app.mkdir()
    source_files = []
    with zipfile.ZipFile(source) as bundle:
        for item in bundle.infolist():
            name = Path(item.filename).relative_to("BeautyStudioAI")
            destination = (app / name).resolve()
            assert destination.is_relative_to(app) and not item.is_dir()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(item))
            source_files.append(name.as_posix())
    assert len(source_files) == 794
    (app / ".runtime").mkdir()
    shutil.copyfile(python_zip, app / ".runtime/python.zip")
    models = json.loads((app / "models/manifest.json").read_text(encoding="utf-8"))["models"]
    for model in models:
        origin = ROOT / "models" / model["filename"]
        assert origin.stat().st_size == model["bytes"] and sha(origin) == model["sha256"]
        destination = app / "models" / model["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    save(folder / "build-plan.json", {"version": VERSION, "revision": REVISION,
         "source_sha256": SOURCE_SHA, "python_zip_sha256": PYTHON_SHA,
         "source_files": source_files, "models": models})
    print("Preparing a fresh private runtime; details in setup.log", flush=True)
    with (folder / "setup.log").open("xb") as log:
        subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
                        "-ExecutionPolicy", "Bypass", "-File", str(app / "scripts/Setup.ps1"),
                        "-SkipPanel", "-SkipModels"], cwd=app, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
        subprocess.run([str(app / ".runtime/python/python.exe"), "-m", "pip", "check"],
                       cwd=app, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    print(json.dumps({"prepared": str(app), "models": len(models), "source_files": len(source_files)}), flush=True)


def reuse_prepared(folder, previous):
    """Use frozen 0.44 sources and only hash-verified base runtime/models from 0.43 r3."""
    prior_report = json.loads((previous / "build-report.json").read_text(encoding="utf-8"))
    inventory = previous / "application/.installer/payload.json"
    expected_inventory = "a883624d7a89aaab9842ef37384d1bc6d0aff6f1bc39cb013867d8531b3ed7a6"
    assert sha(inventory) == expected_inventory == prior_report["payload_manifest_sha256"]
    assert prior_report["version"] == "0.43.0" and prior_report["revision"] == 3
    source = ROOT / f"dist/BeautyStudioAI-{VERSION}-source.zip"
    assert sha(source) == SOURCE_SHA
    manifest = json.loads(inventory.read_text(encoding="utf-8"))
    prior_app = (previous / "application").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    app = folder / "application"
    app.mkdir()
    source_files = []
    with zipfile.ZipFile(source) as bundle:
        for item in bundle.infolist():
            name = Path(item.filename).relative_to("BeautyStudioAI")
            destination = (app / name).resolve()
            assert destination.is_relative_to(app) and not item.is_dir()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(item))
            source_files.append(name.as_posix())
    assert len(source_files) == 794
    for name in ("requirements.txt", "requirements.lock.txt", "scripts/Setup.ps1"):
        assert sha(app / name) == sha(prior_app / name), "Runtime inputs changed: " + name
    models = json.loads((app / "models/manifest.json").read_text(encoding="utf-8"))["models"]
    model_names = {"models/" + row["filename"] for row in models}
    selected = [row for row in manifest["files"] if row["path"].startswith(".runtime/python/")
                or row["path"] in model_names]
    assert model_names <= {row["path"] for row in selected}
    for row in selected:
        origin = (prior_app / row["path"]).resolve()
        destination = (app / row["path"]).resolve()
        assert origin.is_relative_to(prior_app) and destination.is_relative_to(app)
        assert not origin.is_symlink() and origin.stat().st_size == row["bytes"] and sha(origin) == row["sha256"]
        assert not destination.exists()
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    for model in models:
        assert sha(app / "models" / model["filename"]) == model["sha256"]
    save(folder / "build-plan.json", {"version": VERSION, "revision": REVISION,
         "source_sha256": SOURCE_SHA, "source_files": source_files, "models": models,
         "reused_runtime_inventory_sha256": expected_inventory, "reused_files": len(selected),
         "reused_from_version": "0.43.0-r3", "runtime_inputs_unchanged": True})
    with (folder / "reuse-check.log").open("xb") as log:
        subprocess.run([str(app / ".runtime/python/python.exe"), "-m", "pip", "check"],
                       cwd=app, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    print(json.dumps({"prepared": str(app), "source_files": len(source_files),
                      "reused_verified_files": len(selected)}), flush=True)


def nsis_quote(value):
    return str(value).replace("$", "$$").replace('"', '$\\"')


def compile_installer(folder, nsis_zip):
    assert sha(nsis_zip) == NSIS_SHA
    app = folder / "application"
    plan = json.loads((folder / "build-plan.json").read_text(encoding="utf-8"))
    assert plan["source_sha256"] == SOURCE_SHA and plan["revision"] == REVISION
    output = ROOT / f"dist/BeautyStudioAI-{VERSION}-Setup-r{REVISION}.exe"
    assert not output.exists(), "Never overwrite an existing installer."
    compiler = folder / "compiler"
    compiler.mkdir(exist_ok=True)
    with zipfile.ZipFile(nsis_zip) as bundle:
        for item in bundle.infolist():
            assert (compiler / item.filename).resolve().is_relative_to(compiler)
        bundle.extractall(compiler)
    tool = compiler / "nsis-3.13/makensis.exe"
    subprocess.run([str(tool), "/VERSION"], check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    installer = app / ".installer"
    installer.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "packaging/windows/044/Installer.ps1", installer / "Installer.ps1")
    shutil.copyfile(ROOT / "packaging/windows/044/BeautyStudioAI.nsi", installer / "BeautyStudioAI.nsi")
    shutil.copyfile(ROOT / "docs/WINDOWS_INSTALLER_044.md", app / "docs/WINDOWS_INSTALLER_044.md")
    source = ROOT / f"dist/BeautyStudioAI-{VERSION}-source.zip"
    assert sha(source) == SOURCE_SHA
    with zipfile.ZipFile(source) as bundle:
        assert plan["source_files"] == [Path(name).relative_to("BeautyStudioAI").as_posix() for name in bundle.namelist()]
        for name in plan["source_files"]:
            assert (app / name).read_bytes() == bundle.read("BeautyStudioAI/" + name)
    for model in plan["models"]:
        assert sha(app / "models" / model["filename"]) == model["sha256"]
    allowed = [app / name for name in plan["source_files"]]
    allowed += [app / "models" / m["filename"] for m in plan["models"]]
    allowed += sorted(p for p in (app / ".runtime/python").rglob("*") if p.is_file())
    allowed += [installer / "Installer.ps1", installer / "BeautyStudioAI.nsi", app / "docs/WINDOWS_INSTALLER_044.md"]
    assert len(allowed) == len(set(allowed))
    rows = []
    for path in sorted(allowed):
        assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(app)
        relative = path.relative_to(app).as_posix()
        assert not any(part in (".artifacts", "connection.json", "installed-config.json") for part in path.relative_to(app).parts)
        rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha(path)})
    manifest = {"product": "BEAUTY STUDIO AI", "version": VERSION, "revision": REVISION,
                "source_sha256": SOURCE_SHA, "files": rows}
    # This is an unpublished build intermediate; an existing final EXE was refused above.
    (installer / "payload.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    allowed.append(installer / "payload.json")
    instructions, directory = [], None
    for path in sorted(allowed):
        relative = path.relative_to(app)
        if relative.parent != directory:
            directory = relative.parent
            instructions.append(f'SetOutPath "$INSTDIR\\{nsis_quote(directory)}"')
        instructions.append(f'File "{nsis_quote(path)}"')
    include = folder / "payload.nsh"
    include.write_text("\n".join(instructions) + "\n", encoding="utf-8")
    command = [str(tool), "/NOCONFIG", "/INPUTCHARSET", "UTF8", "/V3", f"/DOUTPUT={output}", f"/DPAYLOAD={include}",
               f"/DOPERATIONS={installer / 'Installer.ps1'}", f"/DLICENSE={app / 'LICENSE'}",
               str(ROOT / "packaging/windows/044/BeautyStudioAI.nsi")]
    with (folder / "compile.log").open("xb") as log:
        subprocess.run(command, cwd=folder, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    report = {"version": VERSION, "revision": REVISION, "installer": output.relative_to(ROOT).as_posix(),
              "installer_sha256": sha(output), "bytes": output.stat().st_size,
              "payload_files": len(rows), "payload_bytes": sum(r["bytes"] for r in rows),
              "payload_manifest_sha256": sha(installer / "payload.json"), "source_sha256": SOURCE_SHA,
              "compiler_archive_sha256": NSIS_SHA, "compiler_version": "3.13",
              "digitally_signed": False, "research_data_included": False,
              "optional_research_models_included": False}
    save(folder / "build-report.json", report)
    output.with_suffix(".exe.sha256").write_text(f"{report['installer_sha256']}  {output.name}\n", encoding="ascii")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "reuse", "compile"))
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--nsis-zip", type=Path)
    parser.add_argument("--previous-build", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.build.resolve())
    elif args.action == "reuse":
        if not args.previous_build:
            parser.error("reuse requires --previous-build")
        reuse_prepared(args.build.resolve(), args.previous_build.resolve())
    else:
        if not args.nsis_zip:
            parser.error("compile requires --nsis-zip")
        compile_installer(args.build.resolve(), args.nsis_zip.resolve())
