"""Research API endpoint tests (§17)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from stock_analyzer import api
from stock_analyzer.research.dataset import build_dataset
from tests.fixtures import planted_frames


def test_research_api_404_before_build(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_RESEARCH_DIR", tmp_path)
    monkeypatch.setattr(api, "_RESEARCH_LOG", tmp_path / "research_log.jsonl")
    client = TestClient(api.app)

    st = client.get("/research/status")
    assert st.status_code == 200
    assert st.json()["has_dataset"] is False

    assert client.get("/research/features?split=stock").status_code == 404
    assert client.get("/research/feature/volume_surge?split=stock").status_code == 404
    assert client.post("/research/rule", json={"expr": "rsi < 30", "split": "stock"}).status_code == 404


def test_research_api_endpoints_after_build(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_RESEARCH_DIR", tmp_path)
    log_file = tmp_path / "research_log.jsonl"
    monkeypatch.setattr(api, "_RESEARCH_LOG", log_file)

    frames = planted_frames(n_stocks=10, n_bars=400, seed=99)
    build_dataset(frames=frames, out_dir=tmp_path)

    client = TestClient(api.app)

    # Status has meta without bucket_edges
    st = client.get("/research/status").json()
    assert st["has_dataset"] is True
    assert "bucket_edges" not in st["meta"]
    assert "stock" in st["base_rates"] and "time" in st["base_rates"]

    # Bad split -> 422
    assert client.get("/research/features?split=bogus").status_code == 422
    assert client.get("/research/feature/volume_surge?split=bogus").status_code == 422

    # Boolean feature buckets are yes/no
    feat = client.get("/research/feature/volume_surge?split=stock")
    assert feat.status_code == 200
    bucket_names = [b["bucket"] for b in feat.json()["buckets"]]
    assert bucket_names == ["yes", "no"]

    # Bad expression -> 422
    r_bad = client.post("/research/rule", json={"expr": "not_a_col > 1", "split": "stock"})
    assert r_bad.status_code == 422

    # Valid rule with log=True appends to research log
    r_ok = client.post(
        "/research/rule",
        json={"expr": "vol_ratio > 2.5", "why": "surge test", "split": "stock", "log": True},
    )
    assert r_ok.status_code == 200
    lg = client.get("/research/log").json()["entries"]
    assert len(lg) == 1
    assert lg[0]["expr"] == "vol_ratio > 2.5"
