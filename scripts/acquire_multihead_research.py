"""Download one pinned public six-output retouch model for isolated local research."""
import hashlib
import json

from beautystudio.model_store import ROOT, digest
from scripts.prepare_pixelmaster_audit import CATALOG, CATALOG_SHA256, MODEL, REVISION, get

FOLDER = ROOT / ".artifacts/pixelmaster-multihead-v1"
MANIFEST = ROOT / "data/examples/pixelmaster-multihead-assets-v1.json"
WEIGHT_SHA = "7e9de14fe2a3009acf8706b58ddc90a6bf36c5b05d2d13a0ffdff4322867118e"
WEIGHT_BYTES = 13_853_901


def acquire():
    if digest(CATALOG) != CATALOG_SHA256:
        raise ValueError("Pinned parent publication changed.")
    FOLDER.mkdir(exist_ok=False)
    assets = []
    for filename, size, checksum in (("blemish_multihead.onnx.export.json", 1714, None),
                                      ("blemish_multihead.onnx", WEIGHT_BYTES, WEIGHT_SHA)):
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/ml/exports/retouch/{filename}?download=true"
        value = get(url, size)
        actual = hashlib.sha256(value).hexdigest()
        if len(value) != size or checksum is not None and actual != checksum:
            raise ValueError("Model metadata or weight mismatch.")
        (FOLDER / filename).write_bytes(value)
        assets.append({"path": filename, "url": url, "bytes": size, "sha256": actual})
    exported = json.loads((FOLDER / "blemish_multihead.onnx.export.json").read_text(encoding="utf-8"))
    if exported["onnx_sha256"] != WEIGHT_SHA or exported["onnx_bytes"] != WEIGHT_BYTES:
        raise ValueError("Export metadata identifies another model.")
    manifest = {"protocol": "pixelmaster-multihead-assets-v1", "repository": MODEL, "revision": REVISION,
                "parent_catalog_sha256": CATALOG_SHA256, "assets": assets,
                "published_weight_license": "GPL-3.0-or-later", "training_target_provenance_verified": False,
                "production_enabled": False, "source_archive_contains_weights": False}
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Downloaded assets differ from the shipped manifest.")
    else:
        with MANIFEST.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
    print(json.dumps({"catalog_sha256": digest(MANIFEST), "weight_sha256": WEIGHT_SHA, "weight_bytes": WEIGHT_BYTES}))


if __name__ == "__main__":
    acquire()
