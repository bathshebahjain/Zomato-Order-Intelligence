# Part D – Task 3: Retrieval Strategy Comparison

## Objective
Compare four retrieval strategies using the 16 questions in data/golden_set.json and their expected policy document IDs.

## Retrieval Methods

1. Dense retrieval: Sentence embeddings generated using sentence-transformers/all-MiniLM-L6-v2, with normalised embeddings and cosine similarity.
2. BM25: Keyword-based retrieval using rank-bm25. Text was tokenised using a regular expression that separates letters and digits.
3. Hybrid RRF: Combined dense and BM25 rankings using Reciprocal Rank Fusion, with k=60 and the top 10 results from each method.
4. Hybrid + Cross-Encoder: Reranked the hybrid top 10 candidates using cross-encoder/ms-marco-MiniLM-L-6-v2.

## Evaluation Metrics

- Hit Rate@3: Proportion of questions for which the expected policy appeared in the top three results.
- Mean Reciprocal Rank (MRR): Average reciprocal rank of the expected policy document.

## Results

| Method | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.875 | 0.79375 |
| BM25 | 0.750 | 0.63793 |
| Hybrid RRF | 0.750 | 0.75025 |
| Hybrid + Cross-Encoder | 0.875 | 0.86049 |

## Best Performing Method

Hybrid retrieval followed by cross-encoder reranking achieved the highest MRR of 0.86049 and a Hit Rate@3 of 0.875. It placed the expected policy in the top three for 14 of the 16 questions. Dense retrieval also achieved a Hit Rate@3 of 0.875, but its MRR was lower.

## Failure Analysis

### Failure 1: ZPOL-RF-01 – Wrong or Missing Items
The expected policy ranked seventh for the question: "I never received the paneer roll I paid for, can I get compensated?"

The policy discusses refunds for wrong or missing items reported through the app. The query uses the word "compensated", which differs from the policy's wording about refunds. Other refund-related policies appeared above the correct document.

### Failure 2: ZPOL-DL-02 – Unreachable Delivery Partner
The expected policy ranked eighth for the question: "The delivery partner is not picking up calls."

The policy states that support reassigns the order if the rider cannot be reached for 10 minutes. The query's wording differs from the policy wording. Other rider-related policies appeared among the top results, creating confusion.

## Conclusion
The experiment shows that combining dense and keyword retrieval with cross-encoder reranking can improve the ordering of relevant policies. Hybrid plus cross-encoder achieved the best MRR in this evaluation. However, two questions still ranked outside the top three, showing that retrieval quality can be affected by differences between user wording and policy wording.

## Generated Files
- scripts/partD_retrieval_comparison.py
- reports/partD_retrieval_rankings.csv
- reports/partD_retrieval_metrics.csv
- reports/partD_retrieval_comparison.md
