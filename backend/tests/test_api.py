import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.inference import Recognizer
from backend.app.main import app

ITEM = {"id": "a1", "kind": "char", "x": 1, "y": 2, "w": 30, "h": 40, "color": "#112233", "text": "A"}
SEVEN = [[[0, 0], [50, 0], [100, 0], [80, 60], [50, 150]]]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def png(draw=True, size=200, ink=0, paper=255):
    image = Image.new("L", (size, size), paper)
    if draw:
        ImageDraw.Draw(image).line([(50, 40), (140, 40), (80, 170)], fill=ink, width=16)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return {"file": ("x.png", buffer.getvalue(), "image/png")}


def test_health_and_metadata(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and set(body["models"]) == {"cnn", "vit"}
    assert len(client.get("/model/metadata").json()["classes"]) == 36


@pytest.mark.parametrize("model", ["cnn", "vit", "both"])
@pytest.mark.parametrize("colours", [(0, 255), (255, 0)])
def test_predict_reads_a_seven_in_both_polarities(client, model, colours):
    files = png(ink=colours[0], paper=colours[1])
    r = client.post("/predict", params={"model": model, "mode": "digits"}, files=files)
    assert r.status_code == 200 and r.json()["label"] == "7"


@pytest.mark.parametrize("model", ["cnn", "vit", "both"])
def test_strokes_and_modes(client, model):
    body = {"strokes": SEVEN, "model": model}
    digits = client.post("/predict/strokes", json={**body, "mode": "digits"}).json()
    letters = client.post("/predict/strokes", json={**body, "mode": "letters"}).json()
    assert digits["label"] == "7"
    assert all(s["label"].isalpha() for s in letters["scores"])


@pytest.mark.parametrize("model", ["cnn", "vit", "both"])
def test_visualize_returns_a_png(client, model):
    r = client.post("/predict/visualize", params={"model": model}, files=png())
    assert r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).size == (280, 280)


def test_bad_images_are_refused(client):
    assert client.post("/predict", files={"file": ("x.png", b"hello")}).status_code == 400
    assert client.post("/predict", files=png(draw=False)).status_code == 400
    big = {"file": ("x.png", b"0" * (5 * 1024 * 1024 + 1))}
    assert client.post("/predict", files=big).status_code == 413
    assert client.post("/predict/strokes", json={"strokes": []}).status_code == 422


def test_503_when_no_model_is_loaded(client, tmp_path):
    client.app.state.recognizer = Recognizer(tmp_path)
    assert client.post("/predict", files=png()).status_code == 503
    assert client.get("/health").json()["status"] == "loading"


def test_recording_is_off_by_default(client, monkeypatch, tmp_path):
    body = {"writer": "p1", "label": "7", "raw": SEVEN, "smooth": SEVEN}
    monkeypatch.delenv("AIR_RECORD", raising=False)
    assert client.post("/recordings", json=body).status_code == 403
    monkeypatch.setenv("AIR_RECORD", "1")
    monkeypatch.setenv("AIR_FOLDER", str(tmp_path))
    assert client.post("/recordings", json=body).status_code == 201
    assert json.loads((tmp_path / "p1.jsonl").read_text())["label"] == "7"
    assert client.post("/recordings", json={**body, "writer": "../x"}).status_code == 422


def test_two_people_share_a_board_and_a_late_one_catches_up(client):
    room = client.post("/rooms").json()["id"]
    with client.websocket_connect(f"/ws/rooms/{room}") as a:
        assert a.receive_json() == {"type": "state", "items": []}
        assert a.receive_json()["count"] == 1
        with client.websocket_connect(f"/ws/rooms/{room}") as b:
            b.receive_json(), b.receive_json(), a.receive_json()
            a.send_json({"type": "put", "item": ITEM})
            assert b.receive_json()["item"]["text"] == "A"
            a.send_json({"type": "nonsense"})
            assert a.receive_json()["type"] == "error"
        with client.websocket_connect(f"/ws/rooms/{room}") as late:
            assert late.receive_json()["items"][0]["id"] == "a1"
    other = client.post("/rooms").json()["id"]
    with client.websocket_connect(f"/ws/rooms/{other}") as c:
        assert c.receive_json()["items"] == []


def test_strokes_look_like_emnist():
    from src.data.preprocess import normalize, render_strokes

    out = normalize(render_strokes(SEVEN))
    assert out.shape == (28, 28) and out.max() == 1
    assert np.any(out[2:4] > 0.25) and not out[:1].any()
