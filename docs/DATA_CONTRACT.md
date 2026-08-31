# Data contract

## Catalog

Required columns:

| Column | Type | Constraint |
|---|---|---|
| `item_id` | string | unique, non-null |
| `title` | string | non-null |
| `category` | string | non-null |
| `description` | string | non-null |
| `tags` | string | non-null |
| `price` | numeric | greater than or equal to zero |
| `quality_score` | numeric | between zero and one |

Additional columns are retained and ignored safely by the current model.

## Interactions

Required columns:

| Column | Type | Constraint |
|---|---|---|
| `user_id` | string | non-null; pseudonymous ID recommended |
| `item_id` | string | must exist in catalog |
| `event_type` | enum | `view`, `favorite`, `cart`, `purchase`, or `dismiss` |
| `timestamp` | ISO-8601 timestamp | timezone-aware or parseable as UTC |

The default implicit weights are `view=1`, `favorite=3`, `cart=4`, `purchase=6`, and `dismiss=-2`. These weights are product assumptions and should be tuned with measured online evidence.

## Using measured data

```bash
.venv/bin/python scripts/train.py \
  --items /path/to/catalog.csv \
  --interactions /path/to/interactions.csv \
  --dataset-name production_snapshot_2026_08 \
  --measured-data
```

The `--measured-data` flag changes provenance metadata only. It does not weaken validation.
