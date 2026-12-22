"""Read saved pixels and independently reconstruct direct/Dirichlet donor compositions."""
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIRECT
from scripts.diagnose_transport_composition import OUTPUT as FITTED, checked
from scripts.evaluate_local_repair import cases
from training.data import local_path, read_rgb
from training.local_repair import observations
from training.repair_transport import SIDE, boundary_observations
from training.transport_composition import boundary_weights
from training.train_local_repair import DATA


def direct_solve(reference, support, donors):
    points = np.argwhere(support)
    lookup = {tuple(point): i for i, point in enumerate(points)}
    matrix = np.eye(len(points)) * 4
    rhs = np.zeros((len(points), len(donors), 3), np.float64)
    for (y, x), i in lookup.items():
        rhs[i] = 4 * donors[:, y, x].astype(np.float64)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            neighbour = (y + dy, x + dx)
            rhs[i] -= donors[:, neighbour[0], neighbour[1]]
            if neighbour in lookup:
                matrix[i, lookup[neighbour]] = -1
            else:
                rhs[i] += reference[neighbour]
    return np.linalg.solve(matrix, rhs.reshape(len(points), -1)).reshape(len(points), len(donors), 3).transpose(1, 0, 2)


def verify():
    plan, manifest = checked()
    reports = {"direct": json.loads((DIRECT / "report.json").read_text(encoding="utf-8")),
               "fitted": json.loads((FITTED / "report.json").read_text(encoding="utf-8"))}
    assert all(report["completed"] for report in reports.values())
    indexed = {name: {(row["id"], row["radius"], row["mode"]): row for row in report["rows"]} for name, report in reports.items()}
    verified, raw_difference, quantization_difference = 0, 0., 0
    boundary_checks, modified_components = 0, 0
    for row, case, source, holes in cases(manifest):
        skin = np.asarray(Image.open(local_path(DATA, row["skin"]))) > 0
        _, labels = cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)
        for name, folder in (("direct", DIRECT), ("fitted", FITTED)):
            records = [indexed[name][(row["id"], case["radius"], mode)] for mode in plan["modes"]]
            reconstructed = [source.copy() for _ in records]
            for label, component in enumerate(records[0]["components"], 1):
                x, y = component["origin_xy"]
                support = labels[y:y + SIDE, x:x + SIDE] == label
                expanded = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                donors = []
                for record in records:
                    index = record["choices"][label - 1]
                    assert 0 <= index < len(component["offsets_xy"])
                    dx, dy = component["offsets_xy"][index]
                    assert np.all(skin[y + dy:y + dy + SIDE, x + dx:x + dx + SIDE][expanded])
                    assert not holes[y + dy:y + dy + SIDE, x + dx:x + dx + SIDE][expanded].any()
                    donor = source[y + dy:y + dy + SIDE, x + dx:x + dx + SIDE]
                    corrected = (donor.astype(np.int16) + component["corrections_rgb8"][index]).clip(0, 255).astype(np.uint8)
                    donors.append(corrected)
                    if record["mode"] == "boundary":
                        assert not record["uses_hidden_targets"]
                        assert index == int(np.argmin(component["boundary_scores"]))
                        boundary_checks += 1
                    else:
                        assert record["uses_hidden_targets"]
                donors = np.stack(donors)
                if name == "fitted":
                    reference = source[y:y + SIDE, x:x + SIDE]
                    solved = direct_solve(reference, support, donors)
                    weights, edges = boundary_weights(support.shape, support.tobytes())
                    ey, ex = edges.T
                    differences = reference[ey, ex].astype(np.float64)[None] - donors[:, ey, ex]
                    shifted = donors[:, support].astype(np.float64) + (weights @ differences.transpose(1, 0, 2).reshape(len(edges), -1)).reshape(int(support.sum()), len(donors), 3).transpose(1, 0, 2)
                    raw_difference = max(raw_difference, float(np.abs(solved - shifted).max()))
                    assert raw_difference < 1e-8
                    donors[:, support] = np.rint(solved).clip(0, 255).astype(np.uint8)
                    modified_components += 1
                for result, donor in zip(reconstructed, donors):
                    result[y:y + SIDE, x:x + SIDE][support] = donor[support]
            for record, expected in zip(records, reconstructed):
                path = folder / record["mode"] / row["id"] / f'{case["radius"]}.png'
                assert digest(path) == record["result_sha256"]
                result = read_rgb(path)
                delta = int(np.abs(result.astype(np.int16) - expected).max())
                if name == "direct":
                    assert delta == 0
                else:
                    assert delta <= 1
                    quantization_difference = max(quantization_difference, delta)
                measured = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
                assert measured == record["metrics"] and measured["outside_max_rgb8"] == 0
                verified += 1
    assert verified == 1152 and modified_components == 576 and boundary_checks == 1152
    summary = {"completed": True, "verified_images_and_metrics": verified, "boundary_selection_components_checked": boundary_checks,
               "independent_dirichlet_components": modified_components, "independent_float64_solution_max_abs": raw_difference,
               "independent_rgb8_rounding_max_difference": quantization_difference,
               "reports": {name: {"report_sha256": digest(folder / "report.json"), "variants": reports[name]["variants"]}
                           for name, folder in (("direct", DIRECT), ("fitted", FITTED))},
               "flat_controls": reports["fitted"]["flat_controls"], "code_sha256": digest(ROOT / "scripts/verify_transport_diagnostics.py"),
               "production_enabled": False, "professional_quality_verified": False, "neural_model_trained": False}
    with (ROOT / "docs/results/transport-diagnostics-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps({key: value for key, value in summary.items() if key not in ("reports", "flat_controls")}))


if __name__ == "__main__":
    verify()
