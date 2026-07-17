"""
SearchTech Solutions - Production Vector Search API with Re-ranking
=====================================================================

Two-stage retrieval pipeline:
  Stage 1 (Retrieval): metadata filter -> cosine similarity -> top_k
  Stage 2 (Re-ranking): lookup pre-computed cross-encoder scores -> top_n

Run locally:
    pip install fastapi uvicorn
    uvicorn main:app --host 0.0.0.0 --port 8000

Endpoint:
    POST /vector-search
"""

import csv
import json
import math
import os
from typing import Any, Dict, List, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="SearchTech Vector Search API")

# ---------------------------------------------------------------------------
# Data loading (done once at startup)
# ---------------------------------------------------------------------------

DOCUMENTS: List[Dict[str, Any]] = []          # list of document metadata dicts
EMBEDDINGS: Dict[str, List[float]] = {}       # doc_id -> vector
RERANKER_SCORES: Dict[str, Dict[str, float]] = {}  # query_id -> {doc_id: score}


def _coerce(value: str) -> Any:
    """Try to convert a CSV string field to int, else leave as string."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return value


def load_data():
    global DOCUMENTS, EMBEDDINGS, RERANKER_SCORES

    docs_path = os.path.join(BASE_DIR, "documents.csv")
    emb_path = os.path.join(BASE_DIR, "embeddings.json")
    rerank_path = os.path.join(BASE_DIR, "reranker_scores.json")

    documents = []
    with open(docs_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc = dict(row)
            if "year" in doc:
                doc["year"] = _coerce(doc["year"])
            documents.append(doc)

    with open(emb_path, encoding="utf-8") as f:
        embeddings = json.load(f)

    with open(rerank_path, encoding="utf-8") as f:
        reranker_scores = json.load(f)

    DOCUMENTS = documents
    EMBEDDINGS = embeddings
    RERANKER_SCORES = reranker_scores


load_data()


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

FilterValue = Union[str, int, float, Dict[str, Any]]


class SearchRequest(BaseModel):
    query_id: str
    query_vector: List[float]
    top_k: int = Field(gt=0)
    rerank_top_n: int = Field(gt=0)
    filter: Dict[str, FilterValue] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    matches: List[str]


# ---------------------------------------------------------------------------
# Stage 1: Filtering
# ---------------------------------------------------------------------------

def matches_filter(doc: Dict[str, Any], filt: Dict[str, FilterValue]) -> bool:
    for field, condition in filt.items():
        doc_value = doc.get(field)

        if isinstance(condition, dict):
            for op, target in condition.items():
                if op == "gte":
                    if doc_value is None or not (doc_value >= target):
                        return False
                elif op == "lte":
                    if doc_value is None or not (doc_value <= target):
                        return False
                elif op == "gt":
                    if doc_value is None or not (doc_value > target):
                        return False
                elif op == "lt":
                    if doc_value is None or not (doc_value < target):
                        return False
                elif op == "in":
                    if doc_value not in target:
                        return False
                elif op == "eq":
                    if doc_value != target:
                        return False
                elif op == "ne":
                    if doc_value == target:
                        return False
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported filter operator '{op}' for field '{field}'",
                    )
        else:
            # Exact match
            if doc_value != condition:
                return False

    return True


# ---------------------------------------------------------------------------
# Stage 1: Cosine similarity
# ---------------------------------------------------------------------------

def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise HTTPException(
            status_code=400,
            detail=f"query_vector dimensionality ({len(a)}) does not match "
            f"document embedding dimensionality ({len(b)})",
        )
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/vector-search", response_model=SearchResponse)
def vector_search(req: SearchRequest):
    # ---- Stage 1a: metadata filter ----
    filtered_docs = [doc for doc in DOCUMENTS if matches_filter(doc, req.filter)]

    # ---- Stage 1b: cosine similarity + top_k ----
    scored: List[tuple] = []
    for doc in filtered_docs:
        doc_id = doc["doc_id"]
        emb = EMBEDDINGS.get(doc_id)
        if emb is None:
            continue
        sim = cosine_similarity(req.query_vector, emb)
        scored.append((doc_id, sim))

    # Sort descending by similarity, tie-break ascending (lexicographically
    # smaller) doc_id.
    scored.sort(key=lambda t: (-t[1], t[0]))
    top_k_docs = scored[: req.top_k]

    # ---- Stage 2: re-ranking ----
    query_rerank_scores = RERANKER_SCORES.get(req.query_id, {})

    reranked: List[tuple] = []
    for doc_id, _sim in top_k_docs:
        rerank_score = query_rerank_scores.get(doc_id, 0.0)
        reranked.append((doc_id, rerank_score))

    reranked.sort(key=lambda t: (-t[1], t[0]))
    top_n_docs = reranked[: req.rerank_top_n]

    matches = [doc_id for doc_id, _score in top_n_docs]
    return SearchResponse(matches=matches)


@app.get("/")
def health_check():
    return {"status": "ok", "documents_loaded": len(DOCUMENTS)}
