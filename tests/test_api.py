import json
from pathlib import Path
import base64
from fastapi.testclient import TestClient
from api.main import app

from io import BytesIO
from PIL import Image


client = TestClient(app)

# Generate 100x100 white PNG
img = Image.new("RGB", (100, 100), color="white")
buffer = BytesIO()
img.save(buffer, format="PNG")
dummy_image_b64 = base64.b64encode(buffer.getvalue()).decode()

# Minimal landmarks (≥374 points for rotation)
dummy_landmarks = [[{"x": 50.0, "y": 50.0}] * 468]


def test_submit_frontal_crop_success():
    payload = {
        "image": dummy_image_b64,
        "segmentation_map": dummy_image_b64,
        "landmarks": dummy_landmarks,
    }
    response = client.post("/api/v1/frontal/crop/submit", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "svg" in data
    assert "mask_contours" in data
    assert isinstance(data["mask_contours"], dict)


def test_submit_frontal_crop_invalid_payload():
    payload = {"image": "not_base64", "segmentation_map": "", "landmarks": []}
    response = client.post("/api/v1/frontal/crop/submit", json=payload)
    assert response.status_code in [400, 500]


def test_submit_frontal_crop_real_face():
    base_path = Path(__file__).parent / "data"
    face_b64 = base64.b64encode(
        (base_path / "original_image.png").read_bytes()
    ).decode()
    seg_b64 = base64.b64encode(
        (base_path / "segmentation_map.png").read_bytes()
    ).decode()
    with open(base_path / "landmarks.json", "r") as fj:
        landmarks = json.load(fj)

    payload = {"image": face_b64, "segmentation_map": seg_b64, "landmarks": landmarks}
    response = client.post("/api/v1/frontal/crop/submit", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "svg" in data
    assert "mask_contours" in data
    assert isinstance(data["mask_contours"], dict)
    assert len(data["mask_contours"]) > 0
    with open(base_path / "output.svg", "w") as fs:
        fs.write(base64.b64decode(data["svg"]).decode())
