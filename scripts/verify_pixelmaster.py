"""Reconstruct all saved results and replay first/last inputs independently on CPU."""
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_pixelmaster import FILES, OUTPUT, PLAN, checked_plan, measurements, summarize
from training.data import local_path
from training.paired_data import read_pair
from training.pixelmaster_candidate import PixelMasterCandidate


def verify():
    plan = checked_plan()
    report_path = OUTPUT / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(PLAN)
    assert not report["test_images_opened"] and not report["production_enabled"] and not report["network_attempts"]
    verified = []
    for experiment in report["experiments"]:
        dataset = plan["datasets"][experiment["dataset"]]
        base = (ROOT / dataset["manifest"]).parent
        indexed = {row["id"]: row for row in dataset["samples"]}
        rows = []
        candidate = PixelMasterCandidate(experiment["model"], "cpu")
        comparisons = []
        for index, record in enumerate(experiment["rows"]):
            row = indexed[record["id"]]
            assert row["split"] == "validation"
            for key in FILES:
                assert digest(local_path(base, row[key])) == row["files_sha256"][key]
            source, target, editable, protected = read_pair(base, row)
            path = OUTPUT / experiment["model"] / row["id"]
            assert digest(path.with_suffix(".png")) == record["result_sha256"]
            assert digest(path.with_suffix(".npy")) == record["raw_sha256"]
            raw = np.load(path.with_suffix(".npy"), allow_pickle=False)
            saved = np.asarray(Image.open(path.with_suffix(".png")))
            # Independent reconstruction, including exact outside pixels.
            expected = source.copy()
            support = editable & ~protected
            expected[support] = np.rint(np.clip(raw[support], 0, 1).astype(np.float64) * 255).astype(np.uint8)
            assert np.array_equal(saved, expected)
            metrics = measurements(source, target, saved, raw, editable, protected)
            assert all(record[key] == value for key, value in metrics.items())
            rows.append(record)
            if index in (0, len(experiment["rows"]) - 1):
                cpu = candidate.predict(source.astype(np.float32) / 255,
                                        support.astype(np.float32) if candidate.channels == 4 else None)
                maximum = float(np.abs(raw - cpu).max())
                assert maximum <= 1 / 255
                comparisons.append({"id": row["id"], "cpu_dml_max_abs": maximum})
        candidate.close()
        assert summarize(rows, experiment["paired"], plan["gates"]) == experiment["summary"]
        verified.append({"model": experiment["model"], "exact_saved_reconstructions": len(rows),
                         "all_metrics_recomputed_exactly": True, "cpu_replays": comparisons})
    destination = ROOT / "docs/results/pixelmaster-evaluation-v1.json"
    result = {"protocol": report["protocol"], "plan_sha256": digest(PLAN),
              "evaluation_report_sha256": digest(report_path), "verification": verified,
              "experiments": report["experiments"], "completed": True, "production_enabled": False,
              "test_images_opened": False, "professional_quality_verified": False,
              "limitations": report["limitations"], "code_sha256": digest(ROOT / "scripts/verify_pixelmaster.py")}
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"reconstructed": sum(item["exact_saved_reconstructions"] for item in verified),
                      "cpu_replayed": sum(len(item["cpu_replays"]) for item in verified),
                      "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    verify()
