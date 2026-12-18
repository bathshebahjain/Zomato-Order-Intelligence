import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
REPORTS = BASE / "reports"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def tokenize(text):
    return re.findall(r"[a-z]+|\d+", text.lower())

def reciprocal_rank_fusion(rankings, k=60, limit=10):
    scores = {}
    for ranking in rankings:
        for rank, doc_index in enumerate(ranking[:limit], start=1):
            scores[doc_index] = scores.get(doc_index, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)

def evaluate(rankings, questions, expected_ids, docs, method):
    rows = []
    reciprocal_ranks = []
    hits = []

    for question, expected_id, ranking in zip(questions, expected_ids, rankings):
        ranked_ids = [docs[i]["doc_id"] for i in ranking]
        rank = ranked_ids.index(expected_id) + 1 if expected_id in ranked_ids else None
        reciprocal_rank = 1 / rank if rank is not None else 0
        hit = int(rank is not None and rank <= 3)

        reciprocal_ranks.append(reciprocal_rank)
        hits.append(hit)

        rows.append({
            "method": method,
            "question": question,
            "expected_doc_id": expected_id,
            "expected_rank": rank,
            "hit_at_3": hit,
            "reciprocal_rank": reciprocal_rank,
            "top_3": " | ".join(ranked_ids[:3])
        })

    summary = {
        "method": method,
        "hit_rate_at_3": float(np.mean(hits)),
        "mean_reciprocal_rank": float(np.mean(reciprocal_ranks))
    }
    return rows, summary

def main():
    REPORTS.mkdir(exist_ok=True)

    docs = json.load(open(DATA / "help_center.json", encoding="utf-8"))
    golden = json.load(open(DATA / "golden_set.json", encoding="utf-8"))

    questions = [x["question"] for x in golden]
    expected_ids = [x["expected_doc_id"] for x in golden]

    doc_texts = [
        f"Policy ID: {x['doc_id']}\n{x['text']}"
        for x in docs
    ]

    print("Policy documents:", len(docs))
    print("Golden questions:", len(questions))

    print("\nLoading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Encoding policy documents and questions...")
    doc_vectors = embedder.encode(
        doc_texts, normalize_embeddings=True
    )
    query_vectors = embedder.encode(
        questions, normalize_embeddings=True
    )

    dense_rankings = []
    for vector in query_vectors:
        scores = np.dot(doc_vectors, vector)
        dense_rankings.append(
            np.argsort(scores)[::-1].tolist()
        )

    print("Dense retrieval completed.")

    print("\nBuilding BM25 index...")
    tokenized_docs = [tokenize(x) for x in doc_texts]
    bm25 = BM25Okapi(tokenized_docs)

    bm25_rankings = []
    for question in questions:
        scores = bm25.get_scores(tokenize(question))
        bm25_rankings.append(np.argsort(scores)[::-1].tolist())

    print("BM25 retrieval completed.")

    print("\nCombining dense and BM25 rankings with RRF...")
    hybrid_rankings = [
        reciprocal_rank_fusion(
            [dense_rankings[i], bm25_rankings[i]],
            k=60,
            limit=10
        )
        for i in range(len(questions))
    ]
    print("Hybrid retrieval completed.")

    print("\nLoading cross-encoder model...")
    reranker = CrossEncoder(CROSS_ENCODER_MODEL)

    reranked_rankings = []
    for question, ranking in zip(questions, hybrid_rankings):
        candidates = ranking[:10]
        pairs = [
            (question, doc_texts[index])
            for index in candidates
        ]
        scores = reranker.predict(pairs)
        ordered = [
            candidates[i]
            for i in np.argsort(scores)[::-1]
        ]
        reranked_rankings.append(ordered)

    print("Cross-encoder reranking completed.")

    methods = [
        ("Dense", dense_rankings),
        ("BM25", bm25_rankings),
        ("Hybrid_RRF", hybrid_rankings),
        ("Hybrid_CrossEncoder", reranked_rankings)
    ]

    all_rows = []
    summaries = []

    for method, rankings in methods:
        rows, summary = evaluate(
            rankings, questions, expected_ids, docs, method
        )
        all_rows.extend(rows)
        summaries.append(summary)

    detail_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summaries)

    detail_path = REPORTS / "partD_retrieval_rankings.csv"
    summary_path = REPORTS / "partD_retrieval_metrics.csv"

    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\nRETRIEVAL COMPARISON")
    print(summary_df.to_string(index=False))

    print("\nEXPECTED DOCUMENT RANKS")
    print(detail_df.pivot(
        index="expected_doc_id",
        columns="method",
        values="expected_rank"
    ).to_string())

    print("\nSaved:")
    print(detail_path)
    print(summary_path)

if __name__ == "__main__":
    main()
