import json

import httpx
import pytest

import app as app_module
from reco_engine.demo import generate_catalog, generate_interactions
from reco_engine.modeling import HybridRecommender


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def configure_app() -> None:
    items = generate_catalog(items_per_category=3, seed=11)
    interactions = generate_interactions(items, users=30, rows=600, seed=11)
    app_module.app.state.engine = HybridRecommender(latent_factors=8, random_state=11).fit(
        items, interactions
    )
    app_module.app.state.metrics = {
        "status": "passed",
        "dataset": {"is_simulated": True},
        "primary": {"hit_rate_at_10": 0.2},
    }
    app_module.feedback_adjustments.clear()


async def test_health_and_recommendation_contracts():
    configure_app()
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/api/health")
        response = await client.get(
            "/api/recommendations", params={"user_id": "USR-0001", "limit": 5}
        )
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    payload = response.json()
    assert response.status_code == 200
    assert payload["mode"] == "known_user"
    assert len(payload["recommendations"]) == 5


async def test_anonymous_recommendation_and_feedback_rerank():
    configure_app()
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        anonymous = await client.get(
            "/api/recommendations", params={"interests": "Audio,wireless", "limit": 4}
        )
        item_id = anonymous.json()["recommendations"][0]["item_id"]
        accepted = await client.post(
            "/api/feedback",
            content=json.dumps(
                {"user_id": "anonymous", "item_id": item_id, "event_type": "not_interested"}
            ),
            headers={"Content-Type": "application/json"},
        )
    assert anonymous.status_code == 200
    assert anonymous.json()["mode"] == "cold_start"
    assert accepted.status_code == 200
    assert accepted.json()["reranking_active"] is True


async def test_unknown_similar_item_returns_404():
    configure_app()
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/similar/DOES-NOT-EXIST")
    assert response.status_code == 404
