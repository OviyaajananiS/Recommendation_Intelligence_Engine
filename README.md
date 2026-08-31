# Recommendation Intelligence Engine

Production-style hybrid recommendation and ranking platform built with Python, machine learning, Pandas, scikit-learn, FastAPI, and a responsive JavaScript decision dashboard.

The system converts implicit behaviour—views, saves, carts, purchases, and dismissals—into explainable ranked product slates. It supports known-user personalisation, anonymous cold start, session feedback reranking, similar-item discovery, offline strategy comparison, CSV export, and OpenAPI contracts.

> Evidence note: the bundled dataset is deterministic and simulated. The recorded metrics validate the complete software workflow; they are not claims about production conversion, revenue, or user impact.

## Product experience

### Recommendation command center

![PRISM recommendation command center](screenshots/command-center.png)

### Interactive audience lab and cold start

![Audience lab showing anonymous recommendation ranking](screenshots/audience-lab.png)

### Semantic similarity explorer

![Similar item discovery output](screenshots/similarity-explorer.png)

### Reproducible evidence room

![Ranking strategy leaderboard and data evidence](screenshots/evidence-room.png)

## What makes this a real-world project

- **Hybrid ranking:** recency-weighted collaborative filtering, TF-IDF semantic profiles, popularity, and catalog-quality signals.
- **Cold-start serving:** declared interests drive discovery when no user history exists.
- **Safe ranking behavior:** previously consumed items are excluded and negative feedback immediately changes the session slate.
- **Leak-aware evaluation:** the latest high-intent event per eligible user is held out chronologically.
- **Comparable baselines:** hybrid, collaborative, content, and popularity strategies use the same evaluation population.
- **Operational artifacts:** persisted model, metrics, leaderboard, sample recommendations, model card, and data-quality report.
- **Serving contracts:** FastAPI endpoints, validation, errors, CSV export, health state, and interactive API documentation.
- **Governance boundary:** simulated evidence is labelled, known limitations are recorded, and production controls are documented.

## Verified validation run

The checked-in artifacts were generated from 12,000 interactions across 520 users and 160 products. There were zero orphan interactions and zero duplicate catalog IDs. At `K=10`:

| Strategy | Hit rate | NDCG | Catalog coverage | Novelty |
|---|---:|---:|---:|---:|
| Content | 19.85% | 0.090 | 100% | 7.32 bits |
| Hybrid | 19.46% | 0.090 | 100% | 7.30 bits |
| Collaborative | 13.87% | 0.070 | 100% | 7.30 bits |
| Popularity | 4.24% | 0.019 | 10% | 7.05 bits |

The content baseline marginally leads on this synthetic distribution. The hybrid strategy remains the deployed demonstration mode because it exercises the full multi-signal serving path; measured product data should determine production weights and strategy selection.

Machine-readable and human-readable evidence is committed in [`artifacts/metrics.json`](artifacts/metrics.json), [`artifacts/leaderboard.csv`](artifacts/leaderboard.csv), [`artifacts/reproduction-output.txt`](artifacts/reproduction-output.txt), and [`artifacts/test-output.txt`](artifacts/test-output.txt).

## Architecture

```text
catalog + implicit events
          │
          ▼
contract validation ──► chronological holdout ──► ranking evaluation
          │                                         │
          ▼                                         ▼
collaborative + content + trend + quality      metrics/model card
          │
          ▼
persisted ranker ──► FastAPI ──► PRISM//RECO dashboard
                         ▲                  │
                         └── session feedback
```

See [architecture details](docs/ARCHITECTURE.md), the [data contract](docs/DATA_CONTRACT.md), and [responsible recommendation controls](docs/RESPONSIBLE_RECOMMENDATIONS.md).

## Run locally

Python 3.10 or newer is required.

```bash
./scripts/setup.sh
./scripts/reproduce.sh
./scripts/run_dashboard.sh
```

Open the URL printed by the final command. The run script finds a free local port automatically. API documentation is available at `/docs`.

To reproduce the UI screenshots after installing development dependencies:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/playwright install chromium
./scripts/run_dashboard.sh 8550
.venv/bin/python scripts/capture_screenshots.py --base-url http://127.0.0.1:8550
```

## API surface

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | model readiness and service version |
| `GET` | `/api/recommendations` | known-user or cold-start ranked slate |
| `POST` | `/api/feedback` | session-level reranking signal |
| `GET` | `/api/similar/{item_id}` | semantic catalog neighbours |
| `GET` | `/api/metrics` | evaluation, provenance, and data quality |
| `GET` | `/api/users` | demonstration audience profiles |
| `GET` | `/api/catalog` | category coverage summary |
| `GET` | `/api/export/recommendations` | downloadable ranked CSV |

Example cold-start request:

```bash
curl 'http://127.0.0.1:8550/api/recommendations?interests=Audio,wireless&limit=5'
```

## Repository layout

```text
app.py                    FastAPI service
src/reco_engine/          contracts, data generation, and ranking model
web/                      recruiter-facing interactive dashboard
scripts/                  setup, reproduction, serving, and capture tools
tests/                    model, schema, evaluation, and API tests
artifacts/                reproducible metrics and lightweight evidence
data/demo/                deterministic simulated catalog and events
docs/                     architecture, data contract, and governance
```

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

The current suite contains 12 tests spanning data validation, recommendation behavior, chronological evaluation, feedback handling, and API contracts.

## Resume-ready summary

Developed a full-stack hybrid recommendation engine using Python, Pandas, scikit-learn, and FastAPI, combining implicit collaborative filtering, semantic content profiles, recency weighting, cold-start ranking, explainable recommendations, and session feedback. Built chronological ranking evaluation, automated data/API tests, persisted model artifacts, and an interactive monitoring dashboard.

## License

[MIT](LICENSE)
