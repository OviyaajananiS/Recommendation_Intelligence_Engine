"""Leak-aware hybrid ranking model for implicit user feedback."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log2
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema import EVENT_WEIGHTS, validate_catalog, validate_interactions


STRATEGY_WEIGHTS = {
    "hybrid": (0.55, 0.30, 0.10, 0.05),
    "collaborative": (1.00, 0.00, 0.00, 0.00),
    "content": (0.00, 0.85, 0.10, 0.05),
    "popularity": (0.00, 0.00, 0.90, 0.10),
}


def _scale(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    minimum, maximum = float(finite.min()), float(finite.max())
    if maximum - minimum < 1e-12:
        return np.zeros_like(finite)
    return (finite - minimum) / (maximum - minimum)


@dataclass(frozen=True)
class EvaluationResult:
    users: int
    precision_at_10: float
    recall_at_10: float
    ndcg_at_10: float
    hit_rate_at_10: float
    catalog_coverage_at_10: float
    novelty_at_10: float

    def as_dict(self) -> dict:
        return {
            "users": self.users,
            "precision_at_10": round(self.precision_at_10, 6),
            "recall_at_10": round(self.recall_at_10, 6),
            "ndcg_at_10": round(self.ndcg_at_10, 6),
            "hit_rate_at_10": round(self.hit_rate_at_10, 6),
            "catalog_coverage_at_10": round(self.catalog_coverage_at_10, 6),
            "novelty_at_10": round(self.novelty_at_10, 6),
        }


class HybridRecommender:
    """Collaborative + content + popularity ranker for implicit events."""

    def __init__(self, latent_factors: int = 32, random_state: int = 42):
        self.latent_factors = latent_factors
        self.random_state = random_state

    def fit(self, items: pd.DataFrame, interactions: pd.DataFrame) -> "HybridRecommender":
        self.items = validate_catalog(items)
        self.interactions, self.quality_report = validate_interactions(interactions, self.items)
        self.item_ids = self.items["item_id"].astype(str).tolist()
        self.user_ids = sorted(self.interactions["user_id"].astype(str).unique())
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        self.user_to_index = {user_id: index for index, user_id in enumerate(self.user_ids)}

        latest = self.interactions["timestamp"].max()
        weighted = self.interactions.copy()
        age_days = (latest - weighted["timestamp"]).dt.total_seconds() / 86400
        weighted["recency"] = 0.55 + 0.45 * np.exp(-age_days / 180.0)
        weighted["implicit_strength"] = weighted["event_weight"] * weighted["recency"]

        matrix = np.zeros((len(self.user_ids), len(self.item_ids)), dtype=np.float32)
        for row in weighted.itertuples(index=False):
            matrix[self.user_to_index[str(row.user_id)], self.item_to_index[str(row.item_id)]] += float(
                row.implicit_strength
            )
        self.preference_matrix = np.clip(matrix, 0, None)

        factors = min(self.latent_factors, max(2, min(matrix.shape) - 1))
        self.svd = TruncatedSVD(n_components=factors, random_state=self.random_state)
        self.user_embeddings = self.svd.fit_transform(self.preference_matrix)
        collaborative = self.user_embeddings @ self.svd.components_
        self.collaborative_scores = np.vstack([_scale(row) for row in collaborative])

        item_text = (
            self.items["title"].astype(str)
            + " "
            + self.items["category"].astype(str)
            + " "
            + self.items["description"].astype(str)
            + " "
            + self.items["tags"].astype(str)
        )
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=1200)
        self.item_content = self.vectorizer.fit_transform(item_text)
        totals = self.preference_matrix.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1
        self.user_content_profiles = (self.preference_matrix @ self.item_content) / totals

        positive = weighted[weighted["event_weight"] > 0]
        popularity = positive.groupby("item_id")["implicit_strength"].sum()
        self.popularity = _scale(
            np.array([float(popularity.get(item_id, 0.0)) for item_id in self.item_ids])
        )
        self.item_event_counts = Counter(positive["item_id"].astype(str))
        self.quality = self.items["quality_score"].to_numpy(dtype=float)
        self.seen_by_user = {
            user_id: set(group.loc[group["event_weight"] > 0, "item_id"].astype(str))
            for user_id, group in weighted.groupby("user_id")
        }
        self.user_categories = self._build_user_categories(weighted)
        return self

    def _build_user_categories(self, interactions: pd.DataFrame) -> dict[str, list[str]]:
        joined = interactions.merge(self.items[["item_id", "category"]], on="item_id", how="left")
        joined["positive_weight"] = joined["event_weight"].clip(lower=0)
        category_scores = (
            joined.groupby(["user_id", "category"])["positive_weight"].sum().reset_index()
        )
        result: dict[str, list[str]] = {}
        for user_id, group in category_scores.groupby("user_id"):
            result[str(user_id)] = group.sort_values("positive_weight", ascending=False)["category"].head(3).tolist()
        return result

    def _score(
        self,
        user_id: str | None,
        interests: Iterable[str] = (),
        strategy: str = "hybrid",
        adjustments: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
        if strategy not in STRATEGY_WEIGHTS:
            raise ValueError(f"Unknown recommendation strategy: {strategy}")
        known_user = bool(user_id and user_id in self.user_to_index)
        if known_user:
            user_index = self.user_to_index[str(user_id)]
            collaborative = self.collaborative_scores[user_index]
            content = cosine_similarity(
                np.asarray(self.user_content_profiles[user_index]).reshape(1, -1),
                self.item_content,
            ).ravel()
        else:
            collaborative = np.zeros(len(self.item_ids))
            interest_text = " ".join(str(value) for value in interests).strip()
            content = (
                cosine_similarity(self.vectorizer.transform([interest_text]), self.item_content).ravel()
                if interest_text
                else np.zeros(len(self.item_ids))
            )

        cf_weight, content_weight, popularity_weight, quality_weight = STRATEGY_WEIGHTS[strategy]
        if not known_user and strategy == "hybrid":
            cf_weight, content_weight, popularity_weight, quality_weight = (0.0, 0.64, 0.26, 0.10)
        components = {
            "collaborative": _scale(collaborative),
            "content": _scale(content),
            "popularity": self.popularity,
            "quality": self.quality,
        }
        scores = (
            cf_weight * components["collaborative"]
            + content_weight * components["content"]
            + popularity_weight * components["popularity"]
            + quality_weight * components["quality"]
        )
        if adjustments:
            for item_id, adjustment in adjustments.items():
                if item_id in self.item_to_index:
                    scores[self.item_to_index[item_id]] += float(adjustment)
        return scores, components, known_user

    def recommend(
        self,
        user_id: str | None,
        limit: int = 10,
        interests: Iterable[str] = (),
        category: str | None = None,
        strategy: str = "hybrid",
        exclude_seen: bool = True,
        adjustments: dict[str, float] | None = None,
    ) -> list[dict]:
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        scores, components, known_user = self._score(user_id, interests, strategy, adjustments)
        eligible = np.ones(len(self.item_ids), dtype=bool)
        if known_user and exclude_seen:
            for item_id in self.seen_by_user.get(str(user_id), set()):
                eligible[self.item_to_index[item_id]] = False
        if category:
            eligible &= self.items["category"].str.casefold().eq(category.casefold()).to_numpy()
        ranked = np.argsort(-scores)
        selected = [index for index in ranked if eligible[index]][:limit]
        top_categories = self.user_categories.get(str(user_id), list(interests))

        recommendations: list[dict] = []
        for rank, index in enumerate(selected, start=1):
            item = self.items.iloc[index]
            explanation = self._explain(index, str(item["category"]), top_categories, known_user)
            recommendations.append(
                {
                    "rank": rank,
                    "item_id": str(item["item_id"]),
                    "title": str(item["title"]),
                    "category": str(item["category"]),
                    "price": round(float(item["price"]), 2),
                    "quality_score": round(float(item["quality_score"]), 4),
                    "score": round(float(scores[index]), 6),
                    "explanation": explanation,
                    "signals": {
                        name: round(float(values[index]), 4) for name, values in components.items()
                    },
                }
            )
        return recommendations

    def _explain(
        self, item_index: int, category: str, top_categories: list[str], known_user: bool
    ) -> str:
        if category in top_categories:
            return f"Matches your demonstrated interest in {category}"
        if self.popularity[item_index] >= 0.75:
            return "Trending strongly with shoppers who have similar sessions"
        if known_user and self.collaborative_scores[:, item_index].mean() >= 0.55:
            return "Selected from collaborative behaviour across comparable users"
        return "Balances catalog quality with discovery outside your usual categories"

    def similar_items(self, item_id: str, limit: int = 6) -> list[dict]:
        if item_id not in self.item_to_index:
            raise KeyError(item_id)
        index = self.item_to_index[item_id]
        similarity = cosine_similarity(self.item_content[index], self.item_content).ravel()
        similarity[index] = -1
        rows = []
        for rank, candidate in enumerate(np.argsort(-similarity)[:limit], start=1):
            item = self.items.iloc[candidate]
            rows.append(
                {
                    "rank": rank,
                    "item_id": str(item["item_id"]),
                    "title": str(item["title"]),
                    "category": str(item["category"]),
                    "similarity": round(float(similarity[candidate]), 6),
                }
            )
        return rows


def chronological_holdout(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each eligible user's latest high-intent event."""
    ordered = interactions.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
    positive = ordered[ordered["event_type"].isin(["favorite", "cart", "purchase"])]
    eligible = positive.groupby("user_id").filter(lambda group: len(group) >= 2)
    holdout_indices = eligible.sort_values("timestamp").groupby("user_id").tail(1).index
    test = ordered.loc[holdout_indices].sort_values("user_id").reset_index(drop=True)
    train = ordered.drop(index=holdout_indices).reset_index(drop=True)
    return train, test


def evaluate_ranking(
    model: HybridRecommender,
    holdout: pd.DataFrame,
    strategy: str = "hybrid",
    k: int = 10,
) -> EvaluationResult:
    hits = 0
    ndcg = 0.0
    recommended_items: list[str] = []
    novelty_values: list[float] = []
    total_events = max(1, sum(model.item_event_counts.values()))
    for row in holdout.itertuples(index=False):
        recommendations = model.recommend(str(row.user_id), limit=k, strategy=strategy)
        ids = [entry["item_id"] for entry in recommendations]
        recommended_items.extend(ids)
        for item_id in ids:
            probability = (model.item_event_counts.get(item_id, 0) + 1) / (
                total_events + len(model.item_ids)
            )
            novelty_values.append(-log2(probability))
        target = str(row.item_id)
        if target in ids:
            hits += 1
            rank = ids.index(target)
            ndcg += 1.0 / log2(rank + 2)
    users = len(holdout)
    return EvaluationResult(
        users=users,
        precision_at_10=hits / max(1, users * k),
        recall_at_10=hits / max(1, users),
        ndcg_at_10=ndcg / max(1, users),
        hit_rate_at_10=hits / max(1, users),
        catalog_coverage_at_10=len(set(recommended_items)) / max(1, len(model.item_ids)),
        novelty_at_10=float(np.mean(novelty_values)) if novelty_values else 0.0,
    )
