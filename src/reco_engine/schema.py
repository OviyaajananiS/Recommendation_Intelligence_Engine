"""Input contracts and validation for catalog and interaction data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


ITEM_COLUMNS = {
    "item_id",
    "title",
    "category",
    "description",
    "tags",
    "price",
    "quality_score",
}
INTERACTION_COLUMNS = {"user_id", "item_id", "event_type", "timestamp"}
EVENT_WEIGHTS = {
    "view": 1.0,
    "favorite": 3.0,
    "cart": 4.0,
    "purchase": 6.0,
    "dismiss": -2.0,
}


class DataContractError(ValueError):
    """Raised when catalog or interaction data violates the contract."""


@dataclass(frozen=True)
class DataQualityReport:
    users: int
    items: int
    interactions: int
    orphan_interactions: int
    duplicate_items: int


def validate_catalog(items: pd.DataFrame) -> pd.DataFrame:
    missing = ITEM_COLUMNS - set(items.columns)
    if missing:
        raise DataContractError("Missing catalog columns: " + ", ".join(sorted(missing)))
    frame = items.copy()
    if frame["item_id"].duplicated().any():
        raise DataContractError("Catalog item_id values must be unique")
    if frame[list(ITEM_COLUMNS - {"price", "quality_score"})].isna().any().any():
        raise DataContractError("Catalog text identifiers cannot be null")
    frame["price"] = pd.to_numeric(frame["price"], errors="raise")
    frame["quality_score"] = pd.to_numeric(frame["quality_score"], errors="raise")
    if (frame["price"] < 0).any():
        raise DataContractError("Catalog price cannot be negative")
    if not frame["quality_score"].between(0, 1).all():
        raise DataContractError("quality_score must be between 0 and 1")
    return frame.reset_index(drop=True)


def validate_interactions(
    interactions: pd.DataFrame, items: pd.DataFrame
) -> tuple[pd.DataFrame, DataQualityReport]:
    missing = INTERACTION_COLUMNS - set(interactions.columns)
    if missing:
        raise DataContractError("Missing interaction columns: " + ", ".join(sorted(missing)))
    frame = interactions.copy()
    unknown_events = set(frame["event_type"].dropna().unique()) - set(EVENT_WEIGHTS)
    if unknown_events:
        raise DataContractError("Unsupported event types: " + ", ".join(sorted(unknown_events)))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    if frame[["user_id", "item_id", "event_type"]].isna().any().any():
        raise DataContractError("Interaction identifiers and event_type cannot be null")
    catalog_ids = set(items["item_id"].astype(str))
    orphan_mask = ~frame["item_id"].astype(str).isin(catalog_ids)
    orphan_count = int(orphan_mask.sum())
    if orphan_count:
        raise DataContractError(f"Found {orphan_count} interactions for unknown items")
    frame["event_weight"] = frame["event_type"].map(EVENT_WEIGHTS).astype(float)
    report = DataQualityReport(
        users=int(frame["user_id"].nunique()),
        items=int(items["item_id"].nunique()),
        interactions=len(frame),
        orphan_interactions=orphan_count,
        duplicate_items=int(items["item_id"].duplicated().sum()),
    )
    return frame.sort_values("timestamp").reset_index(drop=True), report
