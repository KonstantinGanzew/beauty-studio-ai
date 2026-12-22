"""Acquire the pinned base metadata required by prepare_iclight_research.py."""
import json

from beautystudio.model_store import ROOT, digest
from scripts.prepare_iclight_research import BASE_MODEL, BASE_REVISION
from scripts.survey_facial_highlight_sources import get


def main():
    destination = ROOT / ".artifacts/portrait-lighting-source-audit-v1/models--stablediffusionapi--realistic-vision-v51.json"
    if not destination.parent.is_dir():
        raise ValueError("Run the portrait lighting source audit first.")
    reused = destination.is_file()
    payload = (destination.read_bytes() if reused else
               get(f"https://huggingface.co/api/models/{BASE_MODEL}/revision/{BASE_REVISION}?blobs=true"))
    metadata = json.loads(payload)
    if metadata.get("sha") != BASE_REVISION or metadata.get("gated") is not False:
        raise ValueError("Unexpected IC-Light base revision or access status.")
    if not reused:
        with destination.open("xb") as stream:
            stream.write(payload)
    print(json.dumps({"completed": True, "reused": reused, "sha256": digest(destination)}))


if __name__ == "__main__":
    main()
