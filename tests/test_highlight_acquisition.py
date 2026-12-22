import io
import json
from zipfile import ZipFile

import pytest

from training import acquire_highlight_evaluation as acquisition


def members():
    return [f"dehighlight/test/{group}/{kind}/{index:04d}.png"
            for group, count in (("PSD", 947), ("SHIQ", 1000), ("SSHR", 1000))
            for kind in ("specular", "diffuse") for index in range(count)]


def test_fixed_subset_independent_of_archive_listing_order():
    names = members()
    chosen = acquisition.select_members(names)
    assert chosen == acquisition.select_members(list(reversed(names)))
    assert len(chosen) == 12
    assert all(sum(row[0] == group for row in chosen) == 4 for group in ("PSD", "SHIQ", "SSHR"))
    assert all(target in names for _, _, target in chosen)
    with pytest.raises(ValueError, match="Duplicate"):
        acquisition.select_members(names + [names[0]])
    missing = chosen[0][2]
    with pytest.raises(ValueError, match="Missing paired"):
        acquisition.select_members([name for name in names if name != missing])


def test_cached_acquisition_checks_crc_and_preserves_modified_photo(tmp_path, monkeypatch):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name in members():
            archive.writestr(name, name.encode())
    payload = stream.getvalue()

    class Remote(io.BytesIO):
        def __init__(self, *args, **kwargs):
            super().__init__(payload)
            self.size, self.etag = acquisition.ARCHIVE_BYTES, acquisition.ETAG
            self.transferred_bytes = len(payload)

    monkeypatch.setattr(acquisition, "RemoteZipReader", Remote)
    acquisition.acquire(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    source = tmp_path / manifest["samples"][0]["members"]["input"]["file"]
    initial = source.read_bytes()
    acquisition.acquire(tmp_path)
    assert source.read_bytes() == initial
    source.write_bytes(b"my edited photograph")
    with pytest.raises(ValueError, match="CRC mismatch"):
        acquisition.acquire(tmp_path)
    assert source.read_bytes() == b"my edited photograph"
