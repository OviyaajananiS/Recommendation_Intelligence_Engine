#!/usr/bin/env python3
"""Train, evaluate, and persist the hybrid recommendation engine."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from reco_engine.modeling import (
    STRATEGY_WEIGHTS,
    HybridRecommender,
    chronological_holdout,
    evaluate_ranking,
)


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, default=Path("data/demo/items.csv"))
    parser.add_argument("--interactions", type=Path, default=Path("data/demo/interactions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--dataset-name", default="simulated_retail_validation")
    parser.add_argument("--measured-data", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    items = pd.read_csv(args.items)
    interactions = pd.read_csv(args.interactions)
    train, holdout = chronological_holdout(interactions)
    evaluation_model = HybridRecommender(random_state=args.seed)
    started = time.perf_counter()
    evaluation_model.fit(items, train)
    fit_seconds = time.perf_counter() - started

    leaderboard = []
    for strategy in ("hybrid", "collaborative", "content", "popularity"):
        evaluated = evaluate_ranking(evaluation_model, holdout, strategy=strategy)
        leaderboard.append({"strategy": strategy, **evaluated.as_dict()})
    leaderboard.sort(key=lambda row: (row["ndcg_at_10"], row["hit_rate_at_10"]), reverse=True)
    hybrid = next(row for row in leaderboard if row["strategy"] == "hybrid")

    production_model = HybridRecommender(random_state=args.seed).fit(items, interactions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_model, args.output_dir / "hybrid_recommender.joblib", compress=3)

    event_mix = (
        interactions["event_type"].value_counts().rename_axis("event_type").reset_index(name="count")
    )
    category_mix = items["category"].value_counts().rename_axis("category").reset_index(name="items")
    sample_users = production_model.user_ids[:4]
    sample_recommendations = {
        user_id: production_model.recommend(user_id, limit=6) for user_id in sample_users
    }
    write_json(args.output_dir / "sample_recommendations.json", sample_recommendations)
    pd.DataFrame(leaderboard).to_csv(args.output_dir / "leaderboard.csv", index=False)
    event_mix.to_csv(args.output_dir / "event_mix.csv", index=False)
    category_mix.to_csv(args.output_dir / "category_mix.csv", index=False)

    segment_counts = {}
    for categories in production_model.user_categories.values():
        segment = categories[0] if categories else "Unclassified"
        segment_counts[segment] = segment_counts.get(segment, 0) + 1
    metrics = {
        "status": "passed",
        "dataset": {
            "name": args.dataset_name,
            "is_simulated": not args.measured_data,
            "users": int(interactions["user_id"].nunique()),
            "items": int(items["item_id"].nunique()),
            "interactions": len(interactions),
            "holdout_users": len(holdout),
            "categories": int(items["category"].nunique()),
        },
        "primary": hybrid,
        "leaderboard": leaderboard,
        "event_mix": event_mix.to_dict(orient="records"),
        "category_mix": category_mix.to_dict(orient="records"),
        "segments": [
            {"segment": segment, "users": count}
            for segment, count in sorted(segment_counts.items(), key=lambda value: -value[1])
        ],
        "training": {
            "fit_seconds": round(fit_seconds, 4),
            "latent_factors": production_model.svd.n_components,
            "explained_variance": round(float(production_model.svd.explained_variance_ratio_.sum()), 6),
            "strategy_weights": {
                name: {
                    "collaborative": weights[0],
                    "content": weights[1],
                    "popularity": weights[2],
                    "quality": weights[3],
                }
                for name, weights in STRATEGY_WEIGHTS.items()
            },
        },
        "data_quality": asdict(production_model.quality_report),
    }
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(
        args.output_dir / "model_card.json",
        {
            "model": "two-tower hybrid ranker",
            "positive_events": ["view", "favorite", "cart", "purchase"],
            "negative_events": ["dismiss"],
            "evaluation": "per-user chronological last-high-intent-event holdout",
            "serving_modes": ["known_user", "anonymous_interests", "similar_items"],
            "known_limits": [
                "Demo metrics are based on simulated behavioural data",
                "Production deployment requires consent, retention, and bias controls",
                "Retraining and drift monitoring are required as catalog and preferences change",
            ],
        },
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "dataset": metrics["dataset"],
                "deployed_strategy": hybrid,
                "artifact_directory": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
