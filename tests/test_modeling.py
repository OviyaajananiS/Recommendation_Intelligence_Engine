from reco_engine.demo import generate_catalog, generate_interactions
from reco_engine.modeling import HybridRecommender, chronological_holdout, evaluate_ranking


def fitted_model():
    items = generate_catalog(items_per_category=4, seed=8)
    interactions = generate_interactions(items, users=45, rows=900, seed=8)
    return HybridRecommender(latent_factors=8, random_state=8).fit(items, interactions)


def test_known_user_recommendations_exclude_seen_items():
    model = fitted_model()
    user_id = model.user_ids[0]
    recommendations = model.recommend(user_id, limit=8)
    assert len(recommendations) == 8
    assert not ({row["item_id"] for row in recommendations} & model.seen_by_user[user_id])
    assert all("explanation" in row and "signals" in row for row in recommendations)


def test_cold_start_interests_change_the_ranked_categories():
    model = fitted_model()
    audio = model.recommend(None, interests=["Audio", "wireless"], limit=6)
    fitness = model.recommend(None, interests=["Fitness", "training"], limit=6)
    assert sum(row["category"] == "Audio" for row in audio) >= 4
    assert sum(row["category"] == "Fitness" for row in fitness) >= 4


def test_negative_feedback_removes_item_from_top_position():
    model = fitted_model()
    user_id = model.user_ids[1]
    initial = model.recommend(user_id, limit=5)
    disliked = initial[0]["item_id"]
    reranked = model.recommend(user_id, limit=5, adjustments={disliked: -2.0})
    assert reranked[0]["item_id"] != disliked
    assert disliked not in {row["item_id"] for row in reranked}


def test_similar_items_excludes_source_item():
    model = fitted_model()
    source = model.item_ids[0]
    similar = model.similar_items(source, limit=5)
    assert len(similar) == 5
    assert source not in {row["item_id"] for row in similar}


def test_chronological_evaluation_contract():
    items = generate_catalog(items_per_category=4, seed=3)
    interactions = generate_interactions(items, users=40, rows=850, seed=3)
    train, holdout = chronological_holdout(interactions)
    assert holdout["user_id"].is_unique
    model = HybridRecommender(latent_factors=8, random_state=3).fit(items, train)
    result = evaluate_ranking(model, holdout, k=10)
    assert result.users == len(holdout)
    assert 0 <= result.hit_rate_at_10 <= 1
    assert 0 < result.catalog_coverage_at_10 <= 1
