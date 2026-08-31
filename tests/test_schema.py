import pandas as pd
import pytest

from reco_engine.demo import generate_catalog, generate_interactions
from reco_engine.schema import DataContractError, validate_catalog, validate_interactions


def test_demo_data_satisfies_contract():
    items = generate_catalog(items_per_category=3)
    interactions = generate_interactions(items, users=20, rows=200)
    clean_items = validate_catalog(items)
    clean_interactions, report = validate_interactions(interactions, clean_items)
    assert report.items == 24
    assert report.interactions == 200
    assert clean_interactions["timestamp"].is_monotonic_increasing


def test_missing_catalog_column_is_rejected():
    items = generate_catalog(items_per_category=2).drop(columns=["tags"])
    with pytest.raises(DataContractError, match="tags"):
        validate_catalog(items)


def test_unknown_catalog_reference_is_rejected():
    items = generate_catalog(items_per_category=2)
    interactions = generate_interactions(items, users=10, rows=80)
    interactions.loc[0, "item_id"] = "MISSING-SKU"
    with pytest.raises(DataContractError, match="unknown items"):
        validate_interactions(interactions, items)


def test_unsupported_event_is_rejected():
    items = generate_catalog(items_per_category=2)
    interactions = generate_interactions(items, users=10, rows=80)
    interactions.loc[0, "event_type"] = "share"
    with pytest.raises(DataContractError, match="Unsupported event"):
        validate_interactions(interactions, items)
