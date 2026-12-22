"""Record public source metadata; do not download training photos or model weights."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

OUTPUT = ROOT / ".artifacts/facial-highlight-source-survey-v1"
SUMMARY = ROOT / "data/examples/facial-highlight-source-survey-v1.json"
REPOSITORIES = ("msiraj83/SPEC-CGAN", "Deepyanyuan/FaceIntrinsicDecomposition", "dazinovic/polface",
                "kjzju/specular-removal", "alberto-rota/UnReflectAnything")


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "BeautyStudioAI-source-audit"}), timeout=20) as response:
        value = response.read(4_000_001)
    if len(value) > 4_000_000:
        raise ValueError("Source metadata exceeds audit limit.")
    return value


def repository(name):
    folder = OUTPUT / name.replace("/", "--")
    folder.mkdir()
    result = {"repository": name, "url": "https://github.com/" + name, "completed": False, "snapshots": []}
    def snapshot(label, url):
        payload = get(url)
        path = folder / label
        path.write_bytes(payload)
        result["snapshots"].append({"file": str(path.relative_to(ROOT)).replace("\\", "/"),
                                    "url": url, "bytes": len(payload), "sha256": digest(path)})
        return payload
    try:
        info = json.loads(snapshot("repository.json", f"https://api.github.com/repos/{name}"))
        branch = info["default_branch"]
        commit = json.loads(snapshot("commit.json", f"https://api.github.com/repos/{name}/commits/{branch}"))["sha"]
        tree = json.loads(snapshot("tree.json", f"https://api.github.com/repos/{name}/git/trees/{commit}?recursive=1"))
        assert not tree.get("truncated")
        files = [entry["path"] for entry in tree["tree"] if entry["type"] == "blob"]
        readmes = [path for path in files if "/" not in path and path.lower().startswith("readme")]
        license_paths = [path for path in files if path.rsplit("/", 1)[-1].lower().startswith(("license", "copying"))]
        for index, path in enumerate(readmes):
            snapshot(f"readme-{index}.txt", f"https://raw.githubusercontent.com/{name}/{commit}/{path}")
        for index, path in enumerate(license_paths):
            if "/" not in path:
                snapshot(f"root-license-{index}.txt", f"https://raw.githubusercontent.com/{name}/{commit}/{path}")
        result.update(completed=True, default_branch=branch, revision=commit, files=len(files),
                      readme_paths=readmes, license_paths=license_paths, api_license=info.get("license"),
                      weight_paths=[path for path in files if path.endswith((".onnx", ".pth", ".pt", ".safetensors", ".mdl"))],
                      data_document_paths=[path for path in files if ("data" in path.lower() or "license" in path.lower()) and path.endswith((".md", ".txt", ".yml", ".yaml"))])
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    return result


def main():
    OUTPUT.mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(repository, REPOSITORIES))
    report = {"protocol": "facial-highlight-source-survey-v1", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "repositories": results, "source_code_sha256": digest(ROOT / "scripts/survey_facial_highlight_sources.py"),
              "photos_downloaded": False, "weights_downloaded": False, "vendor_code_executed": False,
              "limitations": "Repository metadata and README availability do not establish dataset rights, functional weights or professional retouching quality. Nested dependency licenses do not license a dataset."}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    for row in results:
        print(json.dumps({key: row.get(key) for key in ("repository", "completed", "revision", "files", "license_paths", "weight_paths", "error")}), flush=True)
    print(json.dumps({"summary_sha256": digest(SUMMARY)}), flush=True)


if __name__ == "__main__":
    main()
