import numpy as np
import pytest
from fastapi.testclient import TestClient

from wpguard.calibration import onnx_probabilities
from wpguard.detector import Detector, Model
from wpguard.evaluate import smooth
from wpguard.features import extract
from wpguard.fleet import Device, SimulatedCharger
from wpguard.plant import FAULTS, SENSORS, simulate
from wpguard.server import create_app

READING = {"v1": 8, "i1": 1.8, "i2": 1.2, "p_in": 14, "p_out": 13, "t1": 30, "t2": 28, "t_amb": 21}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(str(tmp_path / "t.db"), demo=False)) as c:
        yield c


def test_live_detector_matches_batch_scoring():
    """The service sees one second at a time; scoring runs whole sessions. They must agree."""
    model = Model()
    s = simulate("ev-11kw", 3, 11, seconds=120)
    batch = smooth(onnx_probabilities(model, extract(s.charger, s.readings))[..., 1])
    for i in range(3):
        d = Detector(model, s.charger)
        live = [
            d.step({k: float(v) for k, v in zip(SENSORS, row, strict=True)}).probs["foreign_object"]
            for row in s.readings[i]
        ]
        assert np.allclose(live, batch[i], atol=1e-4)


def test_large_object_cuts_power_and_stays_cut():
    device = Device("pad", "pad-15w", Model())
    sim = SimulatedCharger(device, seed=5)
    for _ in range(60):
        assert sim.tick() == []
    sim.inject("foreign_object", 0.9)
    events = [e for _ in range(120) for e in sim.tick()]
    assert [e.kind for e in events] == ["foreign_object"]
    assert events[0].object_temp < 60
    assert device.power_cut
    sim.inject("normal", 0)
    for _ in range(50):
        sim.tick()
    assert device.power_cut  # removing the object does not bring the power back
    assert device.history[-1]["p_out"] == 0


def test_register_and_send_readings(client):
    assert client.post("/api/devices", json={"id": "bench-1", "charger": "pad-15w"}).status_code == 201
    assert client.post("/api/devices", json={"id": "bench-1", "charger": "pad-15w"}).status_code == 409
    r = client.post("/api/devices/bench-1/readings", json=READING)
    assert r.status_code == 200
    assert set(r.json()["probs"]) == set(FAULTS)
    assert len(client.get("/api/devices/bench-1/history").json()) == 1


def test_bad_input_is_rejected(client):
    client.post("/api/devices", json={"id": "bench-1", "charger": "pad-15w"})
    url = "/api/devices/bench-1/readings"
    assert client.post(url, json={**READING, "t1": 9999}).status_code == 422
    assert client.post(url, content=str({**READING}).replace("'", '"').replace("30", "NaN")).status_code == 422
    assert client.post(url, json={"v1": 1}).status_code == 422
    assert client.post("/api/devices/nope/readings", json=READING).status_code == 404
    assert client.post("/api/devices", json={"id": "../x", "charger": "pad-15w"}).status_code == 422


def test_websocket_streams_readings(client):
    client.post("/api/devices", json={"id": "bench-1", "charger": "pad-15w"})
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["devices"][0]["id"] == "bench-1"
        client.post("/api/devices/bench-1/readings", json=READING)
        message = ws.receive_json()
        while message["type"] != "devices":  # the made-up reading may raise an alarm first
            message = ws.receive_json()
        assert message["devices"][0]["latest"]["p_out"] == 13


def test_api_key_protects_writes(tmp_path):
    with TestClient(create_app(str(tmp_path / "t.db"), demo=False, api_key="k1")) as c:
        body = {"id": "a", "charger": "pad-15w"}
        assert c.post("/api/devices", json=body).status_code == 401
        assert c.post("/api/devices", json=body, headers={"X-API-Key": "k1"}).status_code == 201
        assert c.get("/api/devices").status_code == 200
