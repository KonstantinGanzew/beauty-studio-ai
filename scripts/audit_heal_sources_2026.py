"""Bounded metadata-only follow-up on two newly surfaced Heal data sources."""
from datetime import datetime, timezone
import json
from urllib.error import HTTPError, URLError

from beautystudio.model_store import ROOT, digest
from scripts.survey_facial_highlight_sources import get

OUTPUT = ROOT / ".artifacts/heal-data-followup-v1"


def acquire(name, url):
    result = {"url": url, "completed": False}
    try:
        value = get(url)
        path = OUTPUT / name
        path.write_bytes(value)
        result.update(completed=True, path=str(path.relative_to(ROOT)).replace("\\", "/"),
                      bytes=len(value), sha256=digest(path))
        return result, value
    except HTTPError as error:
        result["http_status"] = error.code
    except (URLError, TimeoutError, ValueError) as error:
        result["error_type"] = type(error).__name__
    return result, None


def main():
    OUTPUT.mkdir(exist_ok=False)
    zenodo, payload = acquire("zenodo-19845729.json", "https://zenodo.org/api/records/19845729")
    if payload:
        body = json.loads(payload)
        zenodo["metadata"] = body.get("metadata")
        zenodo["files"] = [{key: row.get(key) for key in ("key", "size", "checksum")} for row in body.get("files", [])]
    hub, payload = acquire("layered-labs-acne04.json", "https://huggingface.co/api/datasets/Layered-Labs/ACNE04?expand=sha&expand=gated&expand=cardData")
    if payload:
        metadata = json.loads(payload)
        hub["revision"] = metadata["sha"]
        hub["gated"] = metadata.get("gated")
        hub["declared_license"] = metadata.get("cardData", {}).get("license")
        hub["readme"], _ = acquire("layered-labs-acne04-readme.txt",
                                    f"https://huggingface.co/datasets/Layered-Labs/ACNE04/resolve/{metadata['sha']}/README.md")
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "sources": [zenodo, hub],
              "photos_downloaded": False, "annotations_downloaded": False, "training_data_added": False,
              "forms_submitted": False, "account_data_submitted": False,
              "code_sha256": digest(ROOT / "scripts/audit_heal_sources_2026.py")}
    path = ROOT / "data/examples/heal-data-followup-v1.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "sources": [{"url": row["url"], "completed": row["completed"],
                                                     "http_status": row.get("http_status"), "license": row.get("declared_license")} for row in result["sources"]]}), flush=True)


if __name__ == "__main__":
    main()
