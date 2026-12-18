
import csv
import json
import re
from pathlib import Path

from partD_rag_answer import PolicyAssistant

BASE = Path(__file__).resolve().parent.parent
GOLDEN_PATH = BASE / "data" / "golden_set.json"
RUBRIC_PATH = BASE / "prompts" / "judge_rubric.txt"
REPORTS = BASE / "reports"

DIMENSIONS = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Judge did not return a JSON object.")

    result = json.loads(match.group(0))

    for dimension in DIMENSIONS:
        item = result[dimension]

        if isinstance(item, int):
            item = {
                "score": item,
                "reason": "Judge returned a score without a reason."
            }
            result[dimension] = item

        if not isinstance(item, dict):
            raise ValueError(f"Invalid format for {dimension}")

        score = item.get("score")
        reason = item.get("reason")

        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError(f"Invalid score for {dimension}")

        if not isinstance(reason, str):
            raise ValueError(f"Invalid reason for {dimension}")

    return result


def judge_answer(assistant, rubric, question, context, answer):
    prompt = f"""
{rubric}

QUESTION:
{question}

RETRIEVED POLICY CONTEXT:
{context if context else "No policy context was retrieved. The assistant refused."}

ASSISTANT ANSWER:
{answer}

Evaluate this answer. Return valid JSON only.
"""

    messages = [{"role": "user", "content": prompt}]

    inputs = assistant.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    for attempt in range(2):
        import torch

        with torch.no_grad():
            output = assistant.model.generate(
                **inputs,
                max_new_tokens=250,
                do_sample=False,
                pad_token_id=assistant.tokenizer.eos_token_id
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        raw = assistant.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        try:
            return extract_json(raw), raw
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            if attempt == 1:
                raise

    raise ValueError("Judge evaluation failed.")


def main():
    REPORTS.mkdir(exist_ok=True)

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")

    assistant = PolicyAssistant()

    detailed_results = []
    failure_rows = []
    score_totals = {name: 0 for name in DIMENSIONS}

    for index, item in enumerate(golden, start=1):
        question = item["question"]
        expected_id = item["expected_doc_id"]

        print(f"\nEvaluating question {index}/16")

        context, similarity = assistant.retrieve(question)
        answer, answer_similarity = assistant.answer(question)

        retrieved_ids = (
            re.findall(r"Policy ID:\s*([A-Z0-9-]+)", context)
            if context else []
        )

        hit = expected_id in retrieved_ids
        threshold_outcome = (
            "allowed" if similarity >= 0.30 else "refused"
        )

        evaluation, raw_judge = judge_answer(
            assistant, rubric, question, context, answer
        )

        row = {
            "question_id": index,
            "question": question,
            "expected_doc_id": expected_id,
            "retrieved_policy_ids": retrieved_ids,
            "retrieval_hit_at_3": "Yes" if hit else "No",
            "similarity": round(float(similarity), 4),
            "threshold_outcome": threshold_outcome,
            "assistant_answer": answer,
            "judge_scores": evaluation,
            "judge_raw_output": raw_judge
        }

        detailed_results.append(row)

        failure_rows.append({
            "question_id": index,
            "question": question,
            "expected_doc_id": expected_id,
            "retrieval_hit_at_3": "Yes" if hit else "No",
            "threshold_outcome": threshold_outcome,
            "judge_accuracy_score": evaluation["accuracy"]["score"]
        })

        for dimension in DIMENSIONS:
            score_totals[dimension] += evaluation[dimension]["score"]

        print("Retrieval Hit@3:", hit)
        print("Threshold:", threshold_outcome)
        print("Answer:", answer[:250])
        print("Judge scores:", {
            d: evaluation[d]["score"] for d in DIMENSIONS
        })

    means = {
        dimension: round(score_totals[dimension] / len(golden), 3)
        for dimension in DIMENSIONS
    }

    with open(
        REPORTS / "partD_judge_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(detailed_results, f, indent=2)

    with open(
        REPORTS / "partD_judge_failure_table.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=failure_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(failure_rows)

    with open(
        REPORTS / "partD_judge_mean_scores.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["dimension", "mean_score"])
        for dimension, mean in means.items():
            writer.writerow([dimension, mean])

    # Human grading sheet: personally grade the first eight answers.
    with open(
        REPORTS / "partD_human_grading.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id",
            "question",
            "judge_accuracy_score",
            "human_accuracy_score",
            "absolute_difference"
        ])

        for row in detailed_results[:8]:
            writer.writerow([
                row["question_id"],
                row["question"],
                row["judge_scores"]["accuracy"]["score"],
                "",
                ""
            ])

    print("\nMEAN JUDGE SCORES")
    for dimension, mean in means.items():
        print(dimension, ":", mean)

    print("\nSaved:")
    print("reports/partD_judge_results.json")
    print("reports/partD_judge_failure_table.csv")
    print("reports/partD_judge_mean_scores.csv")
    print("reports/partD_human_grading.csv")


if __name__ == "__main__":
    main()
