"""Bounded parallel prefetch for an existing, fixed official portrait acquisition.

Only immutable ZIP members are cached. The acquisition process remains the sole
manifest writer and performs all image, split and duplicate validation afterwards.
"""
import argparse
import csv
import io
import json
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from uuid import uuid4
from zipfile import ZipFile

from beautystudio.model_store import digest
from .acquire_easyportrait import BASE, META_SHA256
from .acquire_photometric_portraits import PROTOCOL, select_subjects
from .remote_zip import RemoteZipReader


def comparable_path(path):
    r"""Compare resolved Windows paths with/without the Win32 extended prefix.

    During concurrent creation, Path.resolve() can retain \\?\ on one path but
    strip it on the other. Normalize only drive/UNC aliases for containment;
    keep the resolved filesystem paths themselves for all I/O.
    """
    if not isinstance(path, PureWindowsPath):
        return path
    text = str(path)
    if text[:8].upper() == '\\\\?\\UNC\\':
        text = '\\\\' + text[8:]
    elif text.startswith('\\\\?\\') and len(text) >= 7 and text[4].isalpha() and text[5:7] == ':\\':
        text = text[4:]
    return PureWindowsPath(text)


def cache_member(archive, name, root):
    root = root.resolve()
    path = (root / name).resolve()
    if not comparable_path(path).is_relative_to(comparable_path(root)) or path.suffix not in (".jpg", ".png"):
        raise ValueError("Invalid portrait cache path.")
    info = archive.getinfo(name)
    if info.file_size > 32 * 1024 * 1024:
        raise ValueError("Oversized portrait archive member.")

    def checked(data):
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError("Cached member differs from the official ZIP.")

    if path.exists():
        checked(path.read_bytes())
        return False
    data = archive.read(info)
    checked(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".prefetch-" + uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)  # Atomic no-replace publication; safe alongside acquisition.
        except FileExistsError:
            checked(path.read_bytes())
    finally:
        temporary.unlink(missing_ok=True)
    return True


def prefetch(output, excludes, workers=4):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four download workers.")
    protocol = json.loads((output / "manifest.json").read_text(encoding="utf-8-sig"))["protocol"]
    if (protocol["name"] != PROTOCOL or digest(output / "meta.zip") != META_SHA256
            or sorted(digest(path) for path in excludes) != protocol["exclude_manifest_sha256"]):
        raise ValueError("Prefetch must match the existing acquisition protocol and exclusions.")
    excluded = set()
    for path in excludes:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("complete") is not True:
            raise ValueError("Incomplete exclusion manifest.")
        excluded.update(row["subject_id"] for row in data["samples"])
    with ZipFile(output / "meta.zip") as metadata:
        rows = list(csv.DictReader(io.StringIO(metadata.read("meta.tsv").decode("utf-8-sig"))))
    selected, groups = select_subjects(rows, excluded, protocol["quotas"])
    if len(excluded) != protocol["excluded_subjects"] or groups != protocol["groups_checked_across_metadata"]:
        raise ValueError("Subject selection changed.")

    def download_partition(partition):
        fetched, archived = 0, []
        with RemoteZipReader(BASE + "annotations.zip") as mask_remote, ZipFile(mask_remote) as masks:
            for split in protocol["quotas"]:
                subset = [row for row in selected if row["set"] == split][partition::workers]
                with RemoteZipReader(BASE + f"{split}.zip") as remote, ZipFile(remote) as photos:
                    for index, row in enumerate(subset):
                        identifier = row["image_name"]
                        fetched += cache_member(photos, f"images/{split}/{identifier}.jpg", output)
                        fetched += cache_member(masks, f"annotations/{split}/{identifier}.png", output)
                        if (index + 1) % 32 == 0:
                            print(json.dumps({"worker": partition, "split": split, "checked": index + 1}), flush=True)
                    archived.append({"archive": f"{split}.zip", "etag": remote.etag, "bytes": remote.size,
                                     "transferred_bytes": remote.transferred_bytes, "requests": remote.requests,
                                     "retries": remote.retries})
            archived.append({"archive": "annotations.zip", "etag": mask_remote.etag, "bytes": mask_remote.size,
                             "transferred_bytes": mask_remote.transferred_bytes, "requests": mask_remote.requests,
                             "retries": mask_remote.retries})
        return {"worker": partition, "cached_members": fetched, "archives": archived}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(download_partition, range(workers)))
    versions = {}
    for result in results:
        for archive in result["archives"]:
            revision = (archive["etag"], archive["bytes"])
            if archive["archive"] in versions and versions[archive["archive"]] != revision:
                raise ValueError("Archive changed between workers; acquisition must verify cached members.")
            versions[archive["archive"]] = revision
    record = {"protocol": protocol, "workers": results, "manifest_modified": False,
              "note": "Cache transport only; run/finish acquire_photometric_portraits for validation."}
    (output / ("prefetch-" + uuid4().hex + ".json")).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"prefetched_members": sum(result["cached_members"] for result in results),
                      "selected_subjects": len(selected), "manifest_modified": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prefetch(args.output, args.exclude, args.workers)
