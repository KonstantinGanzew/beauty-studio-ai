"""Small fixed comparison subset from the authors' public Dehighlight v2 test archive."""
import argparse
import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .remote_zip import RemoteZipReader

URL = "https://www.kaggle.com/api/v1/datasets/download/xuhangc/acm-mm-2024-dehighlight-dataset?datasetVersionNumber=2"
SOURCE_CARD = "https://www.kaggle.com/datasets/xuhangc/acm-mm-2024-dehighlight-dataset"
ARCHIVE_BYTES = 11562611027
ETAG = '"533c56a313b63fb11942663d0d92b27b"'
PROTOCOL = "beauty-highlight-audit-v1:"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def select_members(names):
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive member names.")
    groups = defaultdict(list)
    for path in names:
        if path.startswith("dehighlight/test/") and "/specular/" in path:
            parts = path.split("/")
            if len(parts) != 5 or parts[3] != "specular" or Path(path).suffix.lower() not in (".png", ".jpg"):
                raise ValueError("Unexpected image path.")
            groups[parts[2]].append(path)
    if {key: len(rows) for key, rows in groups.items()} != {"PSD": 947, "SHIQ": 1000, "SSHR": 1000}:
        raise ValueError("Unexpected official v2 test structure.")
    names = set(names)
    selected = []
    for group, paths in sorted(groups.items()):
        for path in sorted(paths, key=lambda value: sha((PROTOCOL + value).encode()))[:4]:
            target = path.replace("/specular/", "/diffuse/")
            if target not in names:
                raise ValueError("Missing paired diffuse image.")
            selected.append((group, path, target))
    return selected


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    prior = {row["id"]: row for row in previous.get("samples", [])}
    rows = []
    with RemoteZipReader(URL, block_size=4 * 1024**2) as remote:
        if remote.size != ARCHIVE_BYTES or remote.etag != ETAG:
            raise ValueError("Pinned upstream archive changed; inspect it before changing this protocol.")
        with ZipFile(remote) as archive:
            selected = select_members(archive.namelist())
            remote.block_size, remote.cache = 262144, b""
            for i, (group, source, target) in enumerate(selected):
                identifier = f"pair-{i:03d}"
                folder = output / identifier
                folder.mkdir(exist_ok=True)
                row = {"id": identifier, "source_subset": group, "members": {}}
                for kind, key in (("input", source), ("target", target)):
                    info = archive.getinfo(key)
                    if info.file_size > 16 * 1024**2:
                        raise ValueError("Image exceeds 16 MiB.")
                    path = folder / (kind + Path(key).suffix.lower())
                    data = path.read_bytes() if path.exists() else archive.read(key)
                    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                        raise ValueError("Local/downloaded image size or ZIP CRC mismatch.")
                    checksum = sha(data)
                    old = prior.get(identifier, {}).get("members", {}).get(kind)
                    if old and (old["sha256"] != checksum or old["archive_key"] != key):
                        raise ValueError("Existing acquisition differs; use a new directory.")
                    if not path.exists():
                        with path.open("xb") as stream:
                            stream.write(data)
                    row["members"][kind] = {"archive_key": key, "file": path.relative_to(output).as_posix(),
                                             "sha256": checksum, "bytes": len(data), "crc": info.CRC}
                rows.append(row)
                print(f"Verified pair {i + 1}/{len(selected)}", flush=True)
        report = {"format_version": 1, "dataset_version": 2, "source": URL, "source_card": SOURCE_CARD,
                  "publisher_declared_license": "MIT; compiled data, original component terms still apply",
                  "archive_bytes": remote.size, "etag": remote.etag,
                  "transferred_bytes_this_run": remote.transferred_bytes,
                  "selection_protocol": "first four by SHA256 per official test subset; no metric-based selection",
                  "hash_protocol_prefix": PROTOCOL,
                  "use": "local model comparison only; no training or redistribution",
                  "limitations": ["Compiled dataset; compiler license does not replace original component terms.",
                                  "Published test directory is not an independent skin-retouch benchmark.",
                                  "No Beauty quality or commercial training-rights claim."], "samples": rows}
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "Dehighlight benchmark compiled by Xiaojiao Guo, Xuhang Chen and coauthors, ACM Multimedia 2024.\n"
        + SOURCE_CARD + "\nhttps://github.com/CXH-Research/DHAN-SHR\n"
        "Components: SHIQ (Fu et al. 2021), PSD (Wu et al. 2022), SSHR (Fu et al. 2023).\n"
        "Kaggle publisher declares MIT. This does not replace the original component terms.\n"
        "Twelve original pairs selected for local comparison. No training or redistribution.\n",
        encoding="utf-8")
    return {key: value for key, value in report.items() if key != "samples"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/local/highlight-evaluation-v1"))
    print(json.dumps(acquire(parser.parse_args().output), indent=2))
