from fastapi.testclient import TestClient

from app.dental import screening
from app.main import app


def test_unavailable_screening(monkeypatch, tmp_path):
    monkeypatch.setattr(screening, "paths", lambda: (tmp_path / "missing.pt", tmp_path / "python"))
    client = TestClient(app)
    assert client.get("/api/v1/screening/status").json() == {"available": False}
    response = client.post("/api/v1/screening", content=b"photo", headers={"Content-Type": "image/jpeg"})
    assert response.status_code == 503


def test_screening_contract_and_limits(monkeypatch, tmp_path):
    checkpoint, python = tmp_path / "model.pt", tmp_path / "python"
    checkpoint.touch()
    checkpoint.with_suffix(".provenance.json").touch()
    python.touch()
    monkeypatch.setattr(screening, "paths", lambda: (checkpoint, python))

    async def predict(content):
        assert content == b"photo"
        return screening.ScreeningResult(findings=[screening.Finding(
            class_name="caries", confidence=0.7, box=(0.1, 0.2, 0.5, 0.6))],
            model_version="test", checkpoint_sha256="a" * 64, provenance="test")

    monkeypatch.setattr(screening, "run_detector", predict)
    client = TestClient(app)
    assert client.get("/api/v1/screening/status").json()["available"]
    assert client.post("/api/v1/screening", content=b"x").status_code == 415
    headers = {"Content-Type": "image/jpeg"}
    assert client.post("/api/v1/screening", content=b"", headers=headers).status_code == 422
    assert client.post("/api/v1/screening", content=b"x" * (screening.MAX_BYTES + 1),
                       headers=headers).status_code == 413
    result = client.post("/api/v1/screening", content=b"photo", headers=headers)
    assert result.status_code == 200
    assert result.json()["findings"][0]["class_name"] == "caries"
