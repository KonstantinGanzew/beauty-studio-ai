import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from training.acquire_scin import download, select_cases, write_identical_or_new
from training.annotate import create_app
from training.annotation import AnnotationStore, case_split, decode_runs, export_reviewed, sha
from training.data import validate_manifest


def workspace(root: Path, count=12):
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    # Deterministically cover all three fixed splits, without pretending these fixtures are photos.
    identifiers = {split: [] for split in ("train", "validation", "test")}
    for i in range(1000):
        key = f"fixture-case-{i}"
        if len(identifiers[case_split(key)]) < count // 3:
            identifiers[case_split(key)].append(key)
    for i, key in enumerate(key for keys in identifiers.values() for key in keys):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[..., 0] = 50 + i * 7
        image[..., 1] = np.arange(64)
        path = root / f"sample-{i}.png"
        Image.fromarray(image).save(path)
        rows.append({"id": f"sample-{i}", "image": path.name, "image_sha256": sha(path),
                     "width": 64, "height": 48, "case_id": key})
    (root / "DATA-LICENSE.txt").write_text("Synthetic engineering test fixtures; not real annotations.")
    (root / "ATTRIBUTION.txt").write_text("BEAUTY STUDIO AI test fixture.")
    manifest = {"format_version": 1, "kind": "annotation-workspace", "dataset": {
        "id": "synthetic-editor-test", "source": "procedural test fixture", "license": "MIT",
        "license_file": "DATA-LICENSE.txt", "rights_note": "Synthetic fixtures only.",
        "use_scope": "research-only", "annotation_kind": "synthetic",
        "grouping_unit": "case", "grouping_reviewed": True,
        "grouping_note": "Fabricated case IDs for an engineering test."}, "samples": rows}
    path = root / "workspace.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def completed(store, identifier):
    payload = store.get(identifier)
    payload.update(runs=[[10, 5, 1], [70, 5, 2]], status="reviewed", reviewer="automated-fixture-test",
                   complete=True)
    return store.save(identifier, payload)


def proposal_fixture(workspace_path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    original = json.loads(workspace_path.read_text())
    samples = []
    for row in original["samples"]:
        scores = np.zeros((row["height"], row["width"]), dtype=np.float32)
        scores[10:20, 10:30] = .9
        scores[30:35, 40:45] = .4
        path = destination / (row["id"] + ".npy")
        np.save(path, scores, allow_pickle=False)
        samples.append({key: row[key] for key in ("id", "width", "height", "image_sha256")}
                       | {"probability": path.name, "probability_sha256": sha(path)})
    path = destination / "manifest.json"
    path.write_text(json.dumps({"format_version": 1, "kind": "annotation-proposals", "ground_truth": False,
                               "workspace_sha256": sha(workspace_path),
                               "model": {"id": "synthetic-engineering-fixture", "sha256": "0" * 64},
                               "samples": samples}))
    return path


def test_proposals_are_read_only_authenticated_and_thresholded(tmp_path):
    path = workspace(tmp_path / "workspace")
    proposal = proposal_fixture(path, tmp_path / "proposals")
    store = AnnotationStore(path, proposal)
    identifier = next(iter(store.rows))
    client = TestClient(create_app(store, "test-secret"))
    endpoint = f"/api/items/{identifier}/proposal"
    assert client.get(endpoint).status_code == 401
    headers = {"Authorization": "Bearer test-secret"}
    returned = client.get(endpoint, headers=headers).json()
    assert returned["ground_truth"] is False
    assert decode_runs(returned["runs"], 64, 48).sum() == 200
    assert sum(length for _, length, _ in store.proposals.get(identifier, .3)["runs"]) == 225
    assert all(row["proposal_available"] for row in store.summary()["samples"])
    assert store.get(identifier)["revision"] == 0 and not store.get(identifier)["runs"]
    assert client.get(endpoint + "?threshold=nan", headers=headers).status_code == 409
    assert client.get(endpoint, headers={**headers, "Origin": "https://example.com"}).status_code == 403


def test_proposals_reject_wrong_source_and_changed_probability(tmp_path):
    path = workspace(tmp_path / "workspace")
    proposal = proposal_fixture(path, tmp_path / "proposals")
    store = AnnotationStore(path, proposal)
    identifier = next(iter(store.rows))
    row = store.proposals.rows[identifier]
    (proposal.parent / row["probability"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="score file changed"):
        store.proposals.get(identifier)
    data = json.loads(proposal.read_text())
    data["workspace_sha256"] = "0" * 64
    proposal.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not match"):
        AnnotationStore(path, proposal)


def test_proposal_history_is_not_erased_and_exports_only_after_explicit_review(tmp_path):
    path = workspace(tmp_path / "workspace")
    proposal = proposal_fixture(path, tmp_path / "proposals")
    store = AnnotationStore(path, proposal)
    for identifier in store.rows:
        payload = store.get(identifier)
        reference = store.proposals.get(identifier)["reference"]
        payload.update(model_assistance=[reference], runs=[[10, 5, 1], [70, 5, 2]])
        saved = store.save(identifier, payload)
        assert saved["status"] == "draft" and not saved["complete"]
        saved.update(status="reviewed", reviewer="synthetic-test", model_assistance=[])
        with pytest.raises(ValueError, match="Explicitly confirm"):
            store.save(identifier, saved)
        saved["complete"] = True
        reviewed = store.save(identifier, saved)
        assert reviewed["model_assistance"] == [reference]
    reloaded = AnnotationStore(path)  # Editing/export still works when hint bundle is not loaded.
    assert reloaded.get(next(iter(store.rows)))["model_assistance"]
    output = tmp_path / "export"
    export_reviewed(path, output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset"]["model_assisted_reviews"] == 12
    assert all(row["annotation_kind"] == "synthetic" and row["model_assistance"] for row in manifest["samples"])


def test_unrecognized_proposal_reference_cannot_be_saved(tmp_path):
    path = workspace(tmp_path / "workspace")
    proposal = proposal_fixture(path, tmp_path / "proposals")
    store = AnnotationStore(path, proposal)
    identifier = next(iter(store.rows))
    payload = store.get(identifier)
    reference = store.proposals.get(identifier)["reference"]
    reference["model_sha256"] = "f" * 64
    payload["model_assistance"] = [reference]
    with pytest.raises(ValueError, match="does not match"):
        store.save(identifier, payload)
    assert store.get(identifier)["revision"] == 0


@pytest.mark.parametrize("kind", ["nan", "outside", "wrong-shape", "wrong-dtype"])
def test_proposal_score_validation(tmp_path, kind):
    path = workspace(tmp_path / "workspace")
    proposal = proposal_fixture(path, tmp_path / "proposals")
    data = json.loads(proposal.read_text())
    row = data["samples"][0]
    scores = np.zeros((48, 64), np.float32)
    if kind == "nan":
        scores[0, 0] = np.nan
    elif kind == "outside":
        scores[0, 0] = 1.01
    elif kind == "wrong-shape":
        scores = scores[:-1]
    else:
        scores = scores.astype(np.float64)
    file = proposal.parent / row["probability"]
    np.save(file, scores, allow_pickle=False)
    row["probability_sha256"] = sha(file)
    proposal.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid proposal score"):
        AnnotationStore(path, proposal)


@pytest.mark.parametrize("runs", [ [[0, 10, 1], [5, 2, 2]], [[3072, 1, 1]], [[0, 1, 3]],
                                   [[True, 1, 1]], [[0, -1, 1]], [[0, 1.5, 1]], "bad"])
def test_invalid_pixel_runs(runs):
    with pytest.raises(ValueError):
        decode_runs(runs, 64, 48)


def test_runs_preserve_exclusive_classes():
    labels = decode_runs([[0, 3, 1], [3, 5, 2], [3069, 3, 1]], 64, 48)
    assert (labels == 1).sum() == 6 and (labels == 2).sum() == 5
    assert labels[0, 3] == 2 and labels[-1, -1] == 1


def test_save_resume_and_stale_revision(tmp_path):
    path = workspace(tmp_path)
    store = AnnotationStore(path)
    payload = store.get("sample-0")
    payload["runs"] = [[10, 5, 1]]
    store.save("sample-0", payload)
    resumed = AnnotationStore(path).get("sample-0")
    assert resumed["runs"] == payload["runs"] and resumed["revision"] == 1
    assert resumed["status"] == "draft" and not resumed["complete"]
    with pytest.raises(ValueError, match="Revision conflict"):
        store.save("sample-0", payload)
    resumed["runs"] = []
    store.save("sample-0", resumed)
    assert len(list((tmp_path / "annotations" / "sample-0").glob("*.json"))) == 2


def test_review_requires_alias_full_review_and_explicit_negative(tmp_path):
    store = AnnotationStore(workspace(tmp_path))
    payload = store.get("sample-0")
    payload["status"] = "reviewed"
    with pytest.raises(ValueError, match="reviewer"):
        store.save("sample-0", payload)
    payload["reviewer"] = "fixture-test"
    with pytest.raises(ValueError, match="full-image"):
        store.save("sample-0", payload)
    payload["complete"] = True
    with pytest.raises(ValueError, match="confirmed-negative"):
        store.save("sample-0", payload)
    payload["confirmed_negative"] = True
    saved = store.save("sample-0", payload)
    assert saved["status"] == "reviewed"
    saved["runs"] = [[0, 1, 1]]
    with pytest.raises(ValueError, match="positive defect"):
        store.save("sample-0", saved)


def test_source_modification_rejected(tmp_path):
    store = AnnotationStore(workspace(tmp_path))
    payload = store.get("sample-0")
    Image.new("RGB", (64, 48), "red").save(tmp_path / "sample-0.png")
    with pytest.raises(ValueError, match="changed"):
        store.save("sample-0", payload)
    with pytest.raises(ValueError, match="checksum"):
        AnnotationStore(tmp_path / "workspace.json")


def test_export_excludes_drafts_preserves_license_and_fixed_cases(tmp_path):
    path = workspace(tmp_path / "source")
    store = AnnotationStore(path)
    for i in range(11):
        completed(store, f"sample-{i}")
    report = export_reviewed(path, tmp_path / "export")
    data = json.loads((tmp_path / "export/manifest.json").read_text())
    assert sum(report["samples"].values()) == 11
    assert report["annotation_kinds"] == {"synthetic": 11}
    assert not (tmp_path / "export/sample-11.png").exists()
    assert "Case-separated only" in report["limitations"][-1]
    assert (tmp_path / "export/DATA-LICENSE.txt").read_bytes() == (path.parent / "DATA-LICENSE.txt").read_bytes()
    for row in data["samples"]:
        assert row["split"] == case_split(row["case_id"])
        mask = np.array(Image.open(tmp_path / "export" / row["defect_mask"]))
        assert (mask == 255).sum() == 5
    with pytest.raises(FileExistsError):
        export_reviewed(path, tmp_path / "export")


def test_export_refuses_incomplete_split_before_writing(tmp_path):
    path = workspace(tmp_path / "source")
    store = AnnotationStore(path)
    for i in range(6):
        completed(store, f"sample-{i}")
    with pytest.raises(ValueError, match="Every fixed split"):
        export_reviewed(path, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_case_group_validation_catches_leakage_and_commercial_claim(tmp_path):
    path = workspace(tmp_path / "source")
    store = AnnotationStore(path)
    for identifier in store.rows:
        completed(store, identifier)
    export_reviewed(path, tmp_path / "export")
    target = tmp_path / "export/manifest.json"
    original = json.loads(target.read_text())
    data = deepcopy(original)
    data["dataset"]["use_scope"] = "commercial-allowed"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="research-only"):
        validate_manifest(target)
    data = deepcopy(original)
    data["samples"][4]["case_id"] = data["samples"][0]["case_id"]
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="leakage through case_id"):
        validate_manifest(target)


def test_local_api_auth_origin_and_save(tmp_path):
    store = AnnotationStore(workspace(tmp_path))
    client = TestClient(create_app(store, "test-token"))
    auth = {"Authorization": "Bearer test-token"}
    assert client.get("/api/workspace").status_code == 401
    assert client.get("/api/workspace", headers={**auth, "Origin": "https://example.com"}).status_code == 403
    assert client.get("/api/workspace", headers={**auth, "Host": "external.invalid"}).status_code == 403
    assert client.get("/api/items/missing", headers=auth).status_code == 404
    assert client.get("/api/items/sample-0/image", headers=auth).status_code == 200
    payload = store.get("sample-0")
    payload["runs"] = [[10, 3, 1]]
    response = client.put("/api/items/sample-0", json=payload, headers=auth)
    assert response.status_code == 200 and response.json()["revision"] == 1
    assert client.put("/api/items/sample-0", json=payload, headers=auth).status_code == 409
    assert client.put("/api/items/sample-0", json=[], headers=auth).status_code == 400
    assert client.get("/editor.js").headers["content-type"].startswith("text/javascript")


def test_scin_selection_keeps_case_labels_separate_from_pixel_targets():
    cases = [{"case_id": str(i), "release": "1.0.0", "body_parts_head_or_neck": "YES",
              "image_1_path": f"images/image-{i}.jpg", "image_1_shot_type": "CLOSE_UP",
              "image_2_path": "", "image_2_shot_type": "", "image_3_path": "", "image_3_shot_type": ""}
             for i in range(3)]
    labels = [{"case_id": "0", "weighted_skin_condition_label": "{'Acne': 1.0}"},
              {"case_id": "1", "weighted_skin_condition_label": "{'Acne': 0.3, 'Other': 0.7}"},
              {"case_id": "2", "weighted_skin_condition_label": "{}"}]
    result = select_cases(cases, labels)
    assert len(result) == 1 and result[0]["case_id"] == "0"
    assert "defect_mask" not in result[0] and "subject_id" not in result[0]
    cases[0]["image_1_path"] = "images/../../outside.jpg"
    with pytest.raises(ValueError, match="image key"):
        select_cases(cases, labels)


def test_scin_cache_checksum_and_upstream_change_fail_closed(tmp_path, monkeypatch):
    import io
    path = tmp_path / "metadata.csv"
    path.write_bytes(b"valid pinned metadata")
    expected = sha(path)
    assert download("https://example.invalid/never-requested", path, expected) == path.read_bytes()
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        download("https://example.invalid/never-requested", path, expected)
    monkeypatch.setattr("training.acquire_scin.urlopen", lambda *a, **k: io.BytesIO(b"upstream changed"))
    new = tmp_path / "new.csv"
    with pytest.raises(ValueError, match="metadata changed"):
        download("https://example.invalid/fixture", new, expected)
    assert not new.exists()


def test_scin_prepared_files_are_not_overwritten(tmp_path):
    path = tmp_path / "prepared.png"
    write_identical_or_new(path, b"fixture-original")
    write_identical_or_new(path, b"fixture-original")
    with pytest.raises(ValueError, match="Existing prepared file differs"):
        write_identical_or_new(path, b"changed")
    assert path.read_bytes() == b"fixture-original"
