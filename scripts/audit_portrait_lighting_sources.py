"""Pin public lighting-source documentation and dependency metadata without model/data downloads."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

from beautystudio.model_store import ROOT, digest
from scripts import survey_facial_highlight_sources as survey

OUTPUT = ROOT / ".artifacts/portrait-lighting-source-audit-v1"
SUMMARY = ROOT / "data/examples/portrait-lighting-source-audit-v1.json"
REPOSITORIES = ("Rex0191/POLARNet", "gobunu/Light-Up-Your-Face",
                "ubisoft/ubisoft-laforge-FFHQ-UV-Intrinsics", "lllyasviel/IC-Light")
HUB = (("models", "GOBUNU/Light-Up-Your-Face"), ("models", "lllyasviel/ic-light"),
       ("models", "SG161222/Realistic_Vision_V5.1_noVAE"), ("models", "briaai/RMBG-1.4"),
       ("datasets", "Rex0191/POLAR"), ("datasets", "GOBUNU/LightYourFace-160K"))


def snapshot(label, url):
    result = {"url": url, "completed": False}
    try:
        value = survey.get(url)
        path = OUTPUT / label
        path.write_bytes(value)
        result.update(completed=True, file=path.relative_to(ROOT).as_posix(), bytes=len(value), sha256=digest(path))
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        result["error"] = {"type": type(error).__name__, "status": getattr(error, "code", None), "message": str(error)}
    return result


def hub(entry):
    kind, name = entry
    # Dataset cards are sufficient here; avoid fetching an enormous per-image file listing.
    query = urlencode({"expand": ["sha", "gated", "cardData"]}, doseq=True) if kind == "datasets" else "blobs=true"
    record = {"kind": kind, "name": name}
    metadata = snapshot(kind + "--" + name.replace("/", "--") + ".json", f"https://huggingface.co/api/{kind}/{name}?{query}")
    record["metadata"] = metadata
    if metadata["completed"]:
        body = json.loads((ROOT / metadata["file"]).read_text(encoding="utf-8"))
        record.update(revision=body["sha"], gated=body.get("gated"), card_license=(body.get("cardData") or {}).get("license"))
        record["weight_files"] = [{"path": item["rfilename"], "bytes": item.get("size"),
                                   "sha256": item.get("lfs", {}).get("sha256")}
                                  for item in body.get("siblings", [])
                                  if item["rfilename"].endswith((".safetensors", ".pt", ".pth", ".bin", ".onnx"))]
        prefix = "datasets/" if kind == "datasets" else ""
        record["readme"] = snapshot(kind + "--" + name.replace("/", "--") + "--readme.txt",
                                    f"https://huggingface.co/{prefix}{name}/resolve/{body['sha']}/README.md")
    return record


def main():
    OUTPUT.mkdir(exist_ok=False)
    survey.OUTPUT = OUTPUT
    with ThreadPoolExecutor(max_workers=3) as executor:
        repositories = list(executor.map(survey.repository, REPOSITORIES))
        hubs = list(executor.map(hub, HUB))
    extras = []
    for row in repositories:
        if not row["completed"]:
            continue
        paths = {"Rex0191/POLARNet": ["OLAT_data_processing/README.md"],
                 "lllyasviel/IC-Light": ["gradio_demo.py", "requirements.txt"]}.get(row["repository"], [])
        for index, path in enumerate(paths):
            extras.append(snapshot(row["repository"].replace("/", "--") + f"--extra-{index}.txt",
                                   f"https://raw.githubusercontent.com/{row['repository']}/{row['revision']}/{path}"))
    extras.append(snapshot("facesdim-data-load.txt", "https://raw.githubusercontent.com/Deepyanyuan/FaceIntrinsicDecomposition/66085fbd969376ea80709ebaa1f6c1427be361b7/data/load.txt"))
    extras.append(snapshot("polar-access-form.html", "https://docs.google.com/forms/d/e/1FAIpQLSeYgTIs89mpS1IGkKON4bp_nsq-BqZioAyCerJTt40Wh2MzcQ/viewform"))
    report = {"protocol": "portrait-lighting-source-audit-v1", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "repositories": repositories, "hub": hubs, "supplementary_documents": extras,
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/audit_portrait_lighting_sources.py", "scripts/survey_facial_highlight_sources.py")},
              "photos_downloaded": False, "weights_downloaded": False, "vendor_code_executed": False,
              "forms_submitted": False, "account_data_submitted": False, "training_performed": False,
              "limitations": "Public documentation and a stated model license do not establish aesthetic quality or license every dependency. Missing/authenticated HTTP responses do not prove a repository never existed. Dataset and model terms must be distinguished."}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    for row in repositories:
        print(json.dumps({key: row.get(key) for key in ("repository", "revision", "completed", "license_paths", "error")}), flush=True)
    for row in hubs:
        print(json.dumps({"hub": row["name"], "completed": row["metadata"]["completed"], "revision": row.get("revision"),
                          "gated": row.get("gated"), "card_license": row.get("card_license"),
                          "weight_files": len(row.get("weight_files", [])), "error": row["metadata"].get("error")}), flush=True)
    print(json.dumps({"summary_sha256": digest(SUMMARY)}), flush=True)


if __name__ == "__main__":
    main()
