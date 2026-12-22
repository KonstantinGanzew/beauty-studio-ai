"""Acquire pinned public metadata, then explicitly selected ONNX files for local research."""
import argparse
import json
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

MODEL = "chocotan2026/pixelmaster"
REVISION = "d5d755bdb0d8986767365370ca9313b7c2d5292d"
CODE_REVISION = "2de19727ac8ea3d39d769b8aea0680d0e5a7ce89"
NAMES = ("neutral_gray", "face_skin_unify", "qyg", "blemish")
FOLDER = ROOT / ".artifacts/pixelmaster-audit-v1"
CATALOG = ROOT / "data/examples/pixelmaster-assets-v1.json"
CATALOG_SHA256 = "69b791352a03e6cbf75de72c6d5fd36a85e5c66540024d3f03508f4c323b525f"


def get(url, maximum=8_000_000):
    with urlopen(Request(url, headers={"User-Agent": "BeautyStudioAI-local-research"}), timeout=60) as response:
        value = response.read(maximum + 1)
    if len(value) > maximum:
        raise ValueError("Unexpected asset size.")
    return value


def prepare():
    FOLDER.mkdir(parents=True, exist_ok=False)
    metadata = json.loads(get(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"))
    if metadata["sha"] != REVISION or metadata.get("gated"):
        raise ValueError("Unexpected public model revision or access requirements.")
    (FOLDER / "hf-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    indexed = {row["rfilename"]: row for row in metadata["siblings"]}
    assets = []
    paths = ["README.md"]
    for name in NAMES:
        paths.extend((f"ml/exports/retouch/{name}.onnx", f"ml/exports/retouch/{name}.onnx.export.json"))
    for name in paths:
        row = indexed[name]
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true"
        kind = "weights" if name.endswith(".onnx") else "metadata"
        if kind == "weights":
            checksum = row["lfs"]["sha256"]
        else:
            destination = FOLDER / "model" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(get(url))
            if destination.stat().st_size != row["size"]:
                raise ValueError("Metadata length mismatch.")
            checksum = digest(destination)
        assets.append({"path": name, "url": url, "bytes": row["size"], "sha256": checksum, "kind": kind})
    references = []
    for name in ["LICENSE", "ml/README.md", *(f"ml/models/{name}/README.md" for name in NAMES)]:
        url = f"https://raw.githubusercontent.com/chocotan/pixelmaster/{CODE_REVISION}/{name}"
        destination = FOLDER / "reference" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(get(url))
        references.append({"path": name, "url": url, "bytes": destination.stat().st_size, "sha256": digest(destination)})
    catalog = {"protocol": "pixelmaster-audit-assets-v1", "repository": MODEL, "revision": REVISION,
               "code_revision": CODE_REVISION, "assets": assets, "references": references,
               "published_weight_license": "GPL-3.0-or-later", "production_enabled": False,
               "training_data_rights_verified": False, "training_images_downloaded": False,
               "scope": "Independent local evaluation; no upstream code execution or redistribution of weights."}
    if CATALOG.exists():
        if digest(CATALOG) != CATALOG_SHA256 or json.loads(CATALOG.read_text(encoding="utf-8")) != catalog:
            raise ValueError("Downloaded metadata does not match the shipped catalog.")
    else:
        with CATALOG.open("x", encoding="utf-8") as stream:
            json.dump(catalog, stream, indent=2)
    print(json.dumps({"catalog_sha256": digest(CATALOG), "metadata_files": 5,
                      "weight_bytes_not_yet_downloaded": sum(row["bytes"] for row in assets if row["kind"] == "weights")}))


def acquire(names):
    if digest(CATALOG) != CATALOG_SHA256:
        raise ValueError("Pinned model catalog changed.")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if catalog["revision"] != REVISION:
        raise ValueError("Catalog revision mismatch.")
    for name in names:
        row = next(row for row in catalog["assets"] if row["path"] == f"ml/exports/retouch/{name}.onnx")
        destination = FOLDER / "model" / row["path"]
        if destination.exists():
            if destination.stat().st_size != row["bytes"] or digest(destination) != row["sha256"]:
                raise ValueError("Existing weight checksum mismatch; do not overwrite.")
        else:
            payload = get(row["url"], row["bytes"])
            import hashlib
            if len(payload) != row["bytes"] or hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("Downloaded weight checksum mismatch.")
            with destination.open("xb") as stream:
                stream.write(payload)
        print(json.dumps({"model": name, "bytes": row["bytes"], "sha256": digest(destination)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", choices=NAMES)
    args = parser.parse_args()
    acquire(args.weights) if args.weights else prepare()
