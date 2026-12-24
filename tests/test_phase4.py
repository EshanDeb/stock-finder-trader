"""Phase 4 tests: /series API shape & no NaN (§17)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from stock_analyzer import api
from tests.fixtures import uptrend_breakout


def test_series_shape_and_no_nan(monkeypatch):
    df = uptrend_breakout()
    monkeypatch.setattr(api, "fetch_ohlcv", lambda sym, years=2.0, refresh=False: df.copy())
    monkeypatch.setattr(api, "attach_benchmark", lambda d, b, years=2.0, refresh=False: d.copy())

    client = TestClient(api.app)
    resp = client.get("/series/TEST?bars=200")
    assert resp.status_code == 200
    assert "NaN" not in resp.text
    payload = resp.json()
    assert payload["symbol"] == "TEST.NS"
    assert len(payload["bars"]) == 200
    assert "signal" in payload
    assert "config" in payload
    assert "short_ma" in payload["config"]
