# Architecture

PRISM//RECO separates offline learning, persisted artifacts, online ranking, and presentation so each part can be tested and replaced independently.

```mermaid
flowchart LR
    A[Catalog CSV] --> V[Data contracts]
    B[Implicit events CSV] --> V
    V --> H[Chronological holdout]
    H --> T[Hybrid training]
    T --> E[Ranking evaluation]
    T --> M[Persisted model]
    E --> R[Metrics and model card]
    M --> API[FastAPI serving layer]
    API --> UI[PRISM//RECO dashboard]
    UI --> F[Session feedback]
    F --> API
```

## Offline path

1. Validate catalog identifiers, prices, quality scores, event types, timestamps, and referential integrity.
2. Hold out the latest high-intent event for every eligible user.
3. Build recency-weighted implicit user-item strengths.
4. Learn latent collaborative factors with truncated SVD.
5. Create TF-IDF item embeddings and weighted user content profiles.
6. Blend collaborative, content, popularity, and catalog-quality signals.
7. Compare all ranking strategies on the same holdout and persist the model, metrics, and model card.

## Online path

- Known users receive collaborative and content-personalised ranking with previously consumed items excluded.
- Anonymous visitors receive content, popularity, and quality ranking from declared interests.
- `like`, `save`, `purchase`, and `not_interested` feedback modify the active session rank immediately.
- Similar-item discovery uses cosine similarity over the persisted catalog embeddings.

The in-memory feedback store is deliberate for the local project. A production deployment should replace it with a low-latency feature store, attach authentication and rate limits, and emit decision telemetry to a durable event stream.
