#!/usr/bin/env python3
"""Generate deterministic catalog and interaction data for software validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from reco_engine.demo import generate_catalog, generate_interactions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo"))
    parser.add_argument("--users", type=int, default=520)
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = generate_catalog(seed=args.seed)
    interactions = generate_interactions(items, users=args.users, rows=args.rows, seed=args.seed)
    items.to_csv(args.output_dir / "items.csv", index=False)
    interactions.to_csv(args.output_dir / "interactions.csv", index=False)
    print(f"Generated {len(items):,} catalog items and {len(interactions):,} interactions")
    print(f"Output: {args.output_dir.resolve()}")
    print("Evidence label: SIMULATED — replace with production events for business claims")


if __name__ == "__main__":
    main()
