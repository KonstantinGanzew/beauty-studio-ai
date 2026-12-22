import time
from io import BytesIO

import pytest
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from beautystudio.jobs import JobManager
from beautystudio.server import create_app
from beautystudio.imaging import load_rgb, save_rgb
from test_pipeline import fake_engines


@pytest.fixture
def client(tmp_path):
    manager = JobManager(tmp_path / "jobs", fake_engines())
    with TestClient(create_app(manager, "test-token")) as client:
        client.headers["Authorization"] = "Bearer test-token"
        yield client


def png(mode="RGB", color=50):
    buffer = BytesIO()
    Image.new(mode, (100, 100), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_authentication_and_cross_origin_boundary(client):
    assert client.get("/js/panel.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/health", headers={"Origin": "https://example.com"}).status_code == 403
    assert client.get("/v1/health", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/v1/jobs/unknown").status_code == 404


@pytest.mark.parametrize("depth", [8, 16])
def test_upload_run_download_and_duplicate_protection(client, tmp_path, depth):
    job = client.post("/v1/jobs").json()["id"]
    assert client.post(f"/v1/jobs/{job}/run", json={"module": "skin_mask"}).status_code == 409
    source = np.full((100, 100, 3), 50 if depth == 8 else 12901,
                     dtype=np.uint8 if depth == 8 else np.uint16)
    input_path = tmp_path / "input.png"
    save_rgb(input_path, source)
    assert client.put(f"/v1/jobs/{job}/upload/input", content=input_path.read_bytes()).status_code == 200
    assert client.post(f"/v1/jobs/{job}/run", json={"module": "skin_mask"}).status_code == 200
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.get(f"/v1/jobs/{job}").json()
        if result["state"] in ("done", "error"):
            break
        time.sleep(.01)
    assert result["state"] == "done", result
    assert result["report"]["outside_mask_max_error"] == 0
    assert result["report"]["bit_depth"] == depth
    download = client.get(f"/v1/jobs/{job}/files/result.png")
    assert download.status_code == 200
    result_path = tmp_path / "result.png"
    result_path.write_bytes(download.content)
    assert np.array_equal(load_rgb(result_path)[0], source)
    assert client.get(f"/v1/jobs/{job}/files/mask.png").status_code == 200
    assert client.get(f"/v1/jobs/{job}/files/protected.png").status_code == 200
    assert client.get(f"/v1/jobs/{job}/files/protection_preview.png").status_code == 200
    assert client.get(f"/v1/jobs/{job}/files/input.png").status_code == 404
    assert client.post(f"/v1/jobs/{job}/run", json={"module": "skin_mask"}).status_code == 409
    assert client.put(f"/v1/jobs/{job}/upload/input", content=png()).status_code == 409
    assert client.delete(f"/v1/jobs/{job}").status_code == 200
    assert client.get(f"/v1/jobs/{job}").status_code == 404


def test_cancellation_before_submission_and_invalid_upload(client):
    job = client.post("/v1/jobs").json()["id"]
    assert client.put(f"/v1/jobs/{job}/upload/input", content=b"not an image").status_code == 400
    assert client.put(f"/v1/jobs/{job}/upload/input", content=png("RGBA")).status_code == 400
    assert client.post(f"/v1/jobs/{job}/cancel").json()["state"] == "cancelled"
    assert client.post(f"/v1/jobs/{job}/run", json={"module": "heal"}).status_code == 409


def test_unimplemented_ai_module_returns_validation_error(client):
    job = client.post("/v1/jobs").json()["id"]
    assert client.post(f"/v1/jobs/{job}/run", json={"module": "skin_tone"}).status_code == 422
