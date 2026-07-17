# SearchTech Vector Search API

Two-stage retrieval pipeline (metadata filter + cosine similarity -> cross-encoder re-rank).

## Run locally
```
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Deploy (e.g. Render / Railway / Fly.io)
Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

## Endpoint
POST /vector-search
```json
{
  "query_id": "Q001",
  "query_vector": [0.1, 0.2, ...],
  "top_k": 10,
  "rerank_top_n": 3,
  "filter": {
    "department": "finance",
    "year": {"gte": 2023, "lte": 2025},
    "region": {"in": ["north_america", "europe"]}
  }
}
```
Response:
```json
{"matches": ["D103", "D088", "D901"]}
```
