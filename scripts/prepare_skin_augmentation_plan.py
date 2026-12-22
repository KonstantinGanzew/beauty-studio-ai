"""Freeze one augmentation hypothesis against the completed unaugmented control."""
import json

from beautystudio.model_store import ROOT, digest
from training.skin_augmentation import VIEWS

PLAN = ROOT / "data/examples/scin-input-augmentation-plan-v1.json"
CONTROL = ROOT / "runs/scin-spatial-decoder-v2/report.json"


def main():
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    previous = control["plan"]
    fields = ("manifest", "manifest_sha256", "model_source", "trainable_parameters", "learning_rate",
              "weight_decay", "steps", "evaluate_every", "seed", "gates", "threshold")
    plan = {key: previous[key] for key in fields}
    code = ("training/skin_augmentation.py", "training/train_skin_augmented.py", "training/partial_skin.py",
            "training/skin_transfer.py", "training/train_partial_skin.py", "training/blemish_candidate.py")
    plan.update(protocol="scin-input-augmentation-v1", views=list(VIEWS),
                optimizer="AdamW", control_report=str(CONTROL.relative_to(ROOT)).replace("\\", "/"),
                control_report_sha256=digest(CONTROL), code_sha256={name: digest(ROOT / name) for name in code},
                purpose="Test whether fixed input diversity reduces the observed decoder overfit without new photos or changed annotations.",
                photometric="Linear RGB exposure +/-0.3 EV with fixed RGB gains (1.04,1,0.96) or (0.96,1,1.04), then sRGB8 quantization. Training only.",
                geometry="Exact horizontal flip or 90-degree rotation applied to both input and sparse labels; no resampling.",
                sampling="Every optimizer step contains all 17 training cases, each with one independently selected view from the five cached true-input forward passes. NumPy default_rng(seed). No augmented validation inputs.",
                loss="Same full-batch class-balanced known-pixel BCE as the control; all unknown 255 pixels excluded.",
                selection="Minimum original development-validation balanced BCE at steps 0,100,...,2000; earliest tie; no threshold tuning.",
                limitations="Only 17 training and 3 reused development crops with assistant draft labels. No expert reference or independent-person test. Augmented views are not new people or new annotations. Passing pilot gates alone does not permit automatic Heal.",
                expert_verified=False, independent_test=False, production_enabled=False,
                reserved_test_pixels_read=False)
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "training_cases": 17, "training_views": 85,
                      "validation_cases": 3, "control_reused": True}))


if __name__ == "__main__":
    main()
