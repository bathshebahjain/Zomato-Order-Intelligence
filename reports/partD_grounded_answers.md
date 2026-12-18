# Part D – Task 4: Grounded Answers and Similarity Guardrail

## Objective
Generate policy-grounded answers using retrieved context and refuse questions when the similarity score is below a selected threshold.

## Grounded Answer Prompt
The prompt in prompts/rag_answer.txt instructs the assistant to:
- Use only retrieved policy information.
- Avoid inventing or assuming customer details.
- Explain alternative conditions when required information is missing.
- Ask for clarification when policy outcomes depend on unknown conditions.
- Mention relevant policy IDs.

## RAG Answer Implementation
The answer function in scripts/partD_rag_answer.py:
1. Encodes the customer question using all-MiniLM-L6-v2.
2. Retrieves the nearest policy documents from ChromaDB.
3. Applies cross-encoder reranking.
4. Uses the local Qwen2.5-0.5B-Instruct model to generate an answer from the retrieved context.
5. Applies a cosine-similarity threshold to refuse unsupported questions.

## Grounded Answer Test
Question: How long until my cancelled order's money comes back?

Retrieved policies:
- ZPOL-RF-02: Full refund before restaurant acceptance within 5 to 7 working days.
- ZPOL-PY-01: Payment reversal when money is debited but no order is placed.
- ZPOL-RF-03: At most 50 percent refund after preparation has started.

The answer was improved to explain both cancellation conditions and ask the customer for clarification, rather than assuming the cancellation stage.

## Similarity Threshold Evaluation

Six thresholds were tested using 16 in-scope golden questions and 8 out-of-scope questions.

| Threshold | In-scope answered | OOS refused | Correct behaviour rate |
|---|---:|---:|---:|
| 0.25 | 16/16 | 3/8 | 79.17% |
| 0.30 | 14/16 | 6/8 | 83.33% |
| 0.35 | 12/16 | 6/8 | 75.00% |
| 0.40 | 11/16 | 8/8 | 79.17% |
| 0.45 | 10/16 | 8/8 | 75.00% |
| 0.50 | 6/16 | 8/8 | 58.33% |

## Selected Threshold
The highest combined correct-behaviour rate was 83.33%, achieved at threshold 0.30. Therefore, threshold 0.30 is the best-performing threshold based on the recorded evaluation.

## Generated Files
- prompts/rag_answer.txt
- data/oos_questions.json
- scripts/partD_rag_answer.py
- scripts/partD_threshold_evaluation.py
- reports/partD_threshold_metrics.csv
- reports/partD_grounded_answers.md

## Near-Domain Grounding Test – Cold Food

Question: Does the platform compensate customers for food that arrives cold?

- Cosine similarity: 0.3444
- Retrieved policies: ZPOL-RF-03, ZPOL-QL-01 and ZPOL-QL-02.
- Initial answer incorrectly suggested a 50% refund.
- Inspection showed that none of the retrieved policies established compensation for cold food.
- A grounding safeguard was added.

Final result: The assistant correctly stated that the available policies do not specify compensation for cold food. It cited ZPOL-QL-01, explained the two-hour food-quality complaint deadline and advised reporting the issue through the app.

This test demonstrated the importance of distinguishing a complaint procedure from a compensation entitlement.
