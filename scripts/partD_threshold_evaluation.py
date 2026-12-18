import json
from pathlib import Path

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    golden = json.load(open(BASE / "data" / "golden_set.json", encoding="utf-8"))
    oos = json.load(open(BASE / "data" / "oos_questions.json", encoding="utf-8"))

    in_scope_questions = [x["question"] for x in golden]
    oos_questions = [x["question"] for x in oos]

    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
    collection = client.get_collection("help_center")

    def similarity(question):
        vector = model.encode(
            question, normalize_embeddings=True
        )
        result = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=1
        )
        return 1 - result["distances"][0][0]

    print("Scoring 16 in-scope questions...")
    in_scores = [similarity(q) for q in in_scope_questions]

    print("Scoring 8 out-of-scope questions...")
    oos_scores = [similarity(q) for q in oos_questions]

    rows = []
    for threshold in THRESHOLDS:
        answered = sum(score >= threshold for score in in_scores)
        refused = sum(score < threshold for score in oos_scores)

        in_scope_rate = answered / len(in_scores)
        oos_refusal_rate = refused / len(oos_scores)
        combined_rate = (answered + refused) / (
            len(in_scores) + len(oos_scores)
        )

        rows.append({
            "threshold": threshold,
            "in_scope_answered": answered,
            "in_scope_answer_rate": in_scope_rate,
            "oos_refused": refused,
            "oos_refusal_rate": oos_refusal_rate,
            "correct_behaviour_rate": combined_rate
        })

    results = pd.DataFrame(rows)
    output = BASE / "reports" / "partD_threshold_metrics.csv"
    results.to_csv(output, index=False)

    print("\nTHRESHOLD EVALUATION")
    print(results.to_string(index=False))
    print("\nSaved:", output)

if __name__ == "__main__":
    main()
