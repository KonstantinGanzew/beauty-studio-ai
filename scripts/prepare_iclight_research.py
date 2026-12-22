"""Pin IC-Light's published SD1.5 foreground-conditioned assets for local research."""
import json
import shutil

from beautystudio.model_store import ROOT, digest
from scripts.survey_facial_highlight_sources import get

OUTPUT = ROOT / ".artifacts/iclight-audit-v1"
CATALOG = ROOT / "data/examples/iclight-assets-v1.json"
BASE_MODEL = "stablediffusionapi/realistic-vision-v51"
BASE_REVISION = "19e3643d7d963c156d01537188ec08f0b79a514a"
ADAPTER_MODEL = "lllyasviel/ic-light"
ADAPTER_REVISION = "9cad1878695f546a7fb9eaca14e2a89131ba5ffe"
BASE_FILES = ("README.md", "model_index.json", "scheduler/scheduler_config.json",
              "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/special_tokens_map.json",
              "tokenizer/tokenizer_config.json", "text_encoder/config.json", "text_encoder/model.safetensors",
              "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
              "vae/config.json", "vae/diffusion_pytorch_model.safetensors")


def main():
    OUTPUT.mkdir(exist_ok=False)
    assets = []
    for model, revision, prefix, selected, metadata_name in (
        (BASE_MODEL, BASE_REVISION, "base/", BASE_FILES, "models--stablediffusionapi--realistic-vision-v51.json"),
        (ADAPTER_MODEL, ADAPTER_REVISION, "", ("README.md", "iclight_sd15_fc.safetensors"), "models--lllyasviel--ic-light.json"),
    ):
        metadata_path = ROOT / ".artifacts/portrait-lighting-source-audit-v1" / metadata_name
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["sha"] == revision and metadata.get("gated") is False
        shutil.copyfile(metadata_path, OUTPUT / metadata_name)
        files = {item["rfilename"]: item for item in metadata["siblings"]}
        for name in selected:
            item = files[name]
            url = f"https://huggingface.co/{model}/resolve/{revision}/{name}?download=true"
            relative = prefix + name
            if name.endswith(".safetensors"):
                assets.append({"path": relative, "url": url, "bytes": item["size"], "sha256": item["lfs"]["sha256"], "kind": "weights"})
            else:
                path = OUTPUT / "model" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(get(url))
                assert path.stat().st_size == item["size"]
                assets.append({"path": relative, "url": url, "bytes": item["size"], "sha256": digest(path), "kind": "metadata"})
    references = []
    source_folder = ROOT / ".artifacts/portrait-lighting-source-audit-v1"
    for source_name, name in (("lllyasviel--IC-Light/root-license-0.txt", "LICENSE-APACHE-2.0.txt"),
                              ("lllyasviel--IC-Light--extra-0.txt", "upstream-gradio-demo.py.txt"),
                              ("lllyasviel--IC-Light--extra-1.txt", "upstream-requirements.txt")):
        destination = OUTPUT / name
        shutil.copyfile(source_folder / source_name, destination)
        references.append({"path": name, "sha256": digest(destination)})
    catalog = {"protocol": "iclight-local-research-v1", "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
               "adapter_model": ADAPTER_MODEL, "adapter_revision": ADAPTER_REVISION,
               "reference_code_revision": "bcf3f29ca85be8a4686215f477b546f5030be8b7",
               "declared_weights_license": "CreativeML Open RAIL-M", "code_license": "Apache-2.0",
               "assets": assets, "references": references,
               "foreground_preparation": "Use existing local MediaPipe foreground segmentation; upstream BRIA assets are not acquired or executed.",
               "upstream_workflow_modified": True, "photos_downloaded": False, "training_performed": False,
               "production_enabled": False, "professional_retouching_quality_verified": False}
    with CATALOG.open("x", encoding="utf-8") as stream:
        json.dump(catalog, stream, indent=2)
    print(json.dumps({"catalog_sha256": digest(CATALOG), "assets": len(assets),
                      "weight_bytes": sum(row["bytes"] for row in assets if row["kind"] == "weights")}), flush=True)


if __name__ == "__main__":
    main()
