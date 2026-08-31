"""Deterministic retail data generator for executable validation evidence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


CATEGORY_CONFIG = {
    "Audio": ("Wave", ["wireless", "immersive", "portable", "studio"]),
    "Computing": ("Core", ["productivity", "creator", "performance", "compact"]),
    "Fitness": ("Pulse", ["training", "recovery", "wellness", "connected"]),
    "Home": ("Habitat", ["smart-home", "comfort", "energy", "minimal"]),
    "Outdoors": ("Trail", ["adventure", "weatherproof", "travel", "lightweight"]),
    "Photography": ("Frame", ["camera", "lighting", "creator", "travel"]),
    "Style": ("Form", ["everyday", "premium", "sustainable", "modern"]),
    "Gaming": ("Arc", ["responsive", "streaming", "rgb", "competitive"]),
}


def generate_catalog(items_per_category: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    item_number = 1
    for category, (family, tags) in CATEGORY_CONFIG.items():
        for position in range(items_per_category):
            selected = rng.choice(tags, size=2, replace=False)
            tier = ["Essential", "Plus", "Pro", "Studio"][position % 4]
            rows.append(
                {
                    "item_id": f"SKU-{item_number:04d}",
                    "title": f"{family} {tier} {position + 1}",
                    "category": category,
                    "description": f"{tier.lower()} {category.lower()} product for {selected[0]} and {selected[1]} use",
                    "tags": f"{selected[0]} {selected[1]} {category.lower()}",
                    "price": round(float(rng.uniform(24, 740)), 2),
                    "quality_score": round(float(rng.uniform(0.62, 0.98)), 4),
                    "inventory_status": "in_stock" if rng.random() > 0.06 else "low_stock",
                }
            )
            item_number += 1
    return pd.DataFrame(rows)


def generate_interactions(
    items: pd.DataFrame, users: int = 520, rows: int = 12000, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    categories = list(CATEGORY_CONFIG)
    item_groups = {
        category: group["item_id"].to_numpy()
        for category, group in items.groupby("category", sort=False)
    }
    profiles: dict[str, list[str]] = {}
    for index in range(users):
        profiles[f"USR-{index + 1:04d}"] = list(rng.choice(categories, size=2, replace=False))

    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    events = np.array(["view", "favorite", "cart", "purchase", "dismiss"])
    event_probability = np.array([0.58, 0.12, 0.13, 0.12, 0.05])
    records: list[dict] = []
    user_ids = list(profiles)
    for event_id in range(rows):
        user_id = str(rng.choice(user_ids))
        preferred = profiles[user_id]
        category = str(rng.choice(preferred if rng.random() < 0.78 else categories))
        item_id = str(rng.choice(item_groups[category]))
        event_type = str(rng.choice(events, p=event_probability))
        records.append(
            {
                "interaction_id": f"EVT-{event_id + 1:06d}",
                "user_id": user_id,
                "item_id": item_id,
                "event_type": event_type,
                "timestamp": (start + timedelta(minutes=int(rng.integers(0, 700000)))).isoformat(),
                "channel": str(rng.choice(["web", "mobile", "store"], p=[0.52, 0.39, 0.09])),
                "session_id": f"SES-{rng.integers(1, 4200):05d}",
            }
        )
    return pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)


def generate_demo_dataset(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = generate_catalog(seed=seed)
    interactions = generate_interactions(items, seed=seed)
    return items, interactions
