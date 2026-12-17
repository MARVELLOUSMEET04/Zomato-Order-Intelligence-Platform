"""Verify both Part F frontends against the FastAPI service without Ollama."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main_module
from mlops import monitoring


ORDER = {
    "restaurant_id": 61,
    "order_ts": "2026-01-22T18:56:00",
    "city": "Hyderabad",
    "items": 3,
    "order_value_inr": 566,
    "distance_km": 3.63,
    "prep_time_min": 15.9,
    "rider_load": 1,
    "weather": "clear",
    "payment_mode": "card",
    "promo_used": 0,
}


def check_pages(client):
    pages = {
        "/journey/": "Order Journey",
        "/journey/support/": "Conversation",
        "/journey/dispatch/": "Delivery time projection",
        "/journey/dispatch/support/": "Policy desk",
    }
    for path, heading in pages.items():
        response = client.get(path)
        assert response.status_code == 200, path
        assert heading in response.text, path
    for path in ("api.js", "app.js", "styles.css", "dispatch/dispatch.css",
                 "dispatch/timeline.js", "support/support.js", "support/support.css"):
        assert client.get(f"/journey/{path}").status_code == 200, path


def check_predictions(client):
    assert client.get("/health").json() == {"status": "ok"}
    versions = client.get("/info").json()["versions"]
    estimates = []
    for weather in ("clear", "heavy_rain"):
        order = {**ORDER, "weather": weather}
        eta = client.post("/predict/eta", json=order)
        risk = client.post("/predict/cancel-risk", json=order)
        assert eta.status_code == risk.status_code == 200
        eta, risk = eta.json(), risk.json()
        assert eta["model_version"] == versions["eta"]
        assert risk["model_version"] == versions["cancel_risk"]
        assert risk["flag"] == (risk["cancel_probability"] >= risk["threshold"])
        estimates.append((eta["eta_minutes"], risk["cancel_probability"]))
    assert estimates[0][0] != estimates[1][0] and estimates[0][1] != estimates[1][1]
    return estimates


def check_support_contract(client):
    payload = {"question": "What does the gift card policy say?"}
    reply = {
        "answer": "Test policy answer",
        "refused": False,
        "sources": ["ZPOL-GC-04"],
        "guardrails": {"grounding": "exact_policy_quote"},
    }
    with patch.object(main_module, "support_answer", return_value=reply) as support:
        response = client.post("/support/ask", json=payload)
        support.assert_called_once_with(payload["question"])
        assert response.status_code == 200 and response.json() == reply
    with patch.object(main_module, "support_answer", side_effect=ConnectionError):
        response = client.post("/support/ask", json=payload)
        assert response.status_code == 200
        assert response.json()["refused"] is True
        assert response.json()["guardrails"]["resource"] == "unavailable"


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        with patch.object(monitoring, "LOG", Path(directory) / "predictions.jsonl"):
            with TestClient(main_module.app) as client:
                check_pages(client)
                estimates = check_predictions(client)
                check_support_contract(client)
    print(f"Frontend integration passed: clear and heavy-rain model outputs {estimates}")
    print("Both frontends, static assets, health, metadata and the support contract passed.")
