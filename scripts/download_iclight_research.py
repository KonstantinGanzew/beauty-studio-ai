"""Download only pinned public IC-Light research weights; inference remains offline."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

CATALOG = ROOT / "data/examples/iclight-assets-v1.json"
CATALOG_SHA = "1bf8036803928abeccb553334b588e4d5e6b7309333ed1914f7ec0fcccdb3d87"
MODEL = ROOT / ".artifacts/iclight-audit-v1/model"


def acquire(row):
    path = (MODEL / row["path"]).resolve()
    if not path.is_relative_to(MODEL.resolve()):
        raise ValueError("Asset escapes research directory.")
    if path.exists():
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("Existing asset changed: " + row["path"])
        return {"path": row["path"], "verified": True, "reused": True}
    if row["kind"] != "weights":
        raise ValueError("Metadata must already have been acquired.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    print(json.dumps({"downloading": row["path"], "bytes": row["bytes"]}), flush=True)
    try:
        request = Request(row["url"], headers={"User-Agent": "BeautyStudioAI-local-research"})
        with urlopen(request, timeout=60) as response, partial.open("xb") as stream:
            received, announced = 0, 0
            while chunk := response.read(4 * 1024 * 1024):
                received += len(chunk)
                if received > row["bytes"]:
                    raise ValueError("Asset exceeds its pinned size.")
                stream.write(chunk)
                if received - announced >= 256 * 1024 * 1024:
                    print(json.dumps({"path": row["path"], "received_mib": received // 1024**2}), flush=True)
                    announced = received
    except HTTPError as error:
        raise RuntimeError(f"Asset {row['path']}: HTTP {error.code}") from None
    except URLError:
        raise RuntimeError("Network failure: " + row["path"]) from None
    if partial.stat().st_size != row["bytes"] or digest(partial) != row["sha256"]:
        raise ValueError("Downloaded asset failed verification: " + row["path"])
    partial.rename(path)
    print(json.dumps({"verified": row["path"]}), flush=True)
    return {"path": row["path"], "verified": True, "reused": False}


def main():
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError("Pinned IC-Light asset catalog changed.")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=2) as executor:
        rows = list(executor.map(acquire, catalog["assets"]))
    result = {"completed": True, "catalog_sha256": CATALOG_SHA, "assets": rows,
              "photos_downloaded": False, "bria_downloaded": False, "vendor_code_executed": False}
    with (MODEL.parent / "download-report.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "verified_assets": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
