
import json
import re
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

CATEGORIES = {
    "wrong_item", "payment_failure", "refund",
    "account", "delivery_delay", "food_quality"
}

# Load the same 100 tickets for both prompt methods
data = pd.read_csv(ROOT / "data/tickets.csv")
evaluation = data.sample(n=100, random_state=42).reset_index(drop=True)

print("Evaluation tickets:", len(evaluation))
print("\nLoading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

def classify(ticket, prompt_file):
    template = (ROOT / "prompts" / prompt_file).read_text(
        encoding="utf-8"
    )
    prompt = template.replace("{ticket_text}", str(ticket))

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated, skip_special_tokens=True
    ).strip()

    try:
        match = re.search(r"\{.*?\}", response, re.DOTALL)
        if not match:
            raise ValueError("No JSON object returned")

        result = json.loads(match.group())
        category = result.get("category")

        if category not in CATEGORIES:
            raise ValueError("Invalid category")

        return category, response, ""

    except Exception as error:
        return None, response, str(error)


results = []

for method, prompt_file in [
    ("zero_shot", "triage_zero_shot.txt"),
    ("few_shot", "triage_few_shot.txt")
]:
    print(f"\nRunning {method} classification...")

    for index, row in evaluation.iterrows():
        predicted, response, error = classify(
            row["text"], prompt_file
        )

        results.append({
            "ticket_id": row["ticket_id"],
            "method": method,
            "actual": row["category"],
            "predicted": predicted,
            "valid": predicted is not None,
            "response": response,
            "error": error
        })

        if (index + 1) % 10 == 0:
            print(f"{index + 1}/100 completed")

results_df = pd.DataFrame(results)
output_dir = ROOT / "reports"
output_dir.mkdir(exist_ok=True)

results_df.to_csv(
    output_dir / "partD_triage_predictions.csv",
    index=False
)

print("\nCLASSIFICATION RESULTS")
for method in ["zero_shot", "few_shot"]:
    subset = results_df[results_df["method"] == method]
    valid = subset[subset["valid"]]

    accuracy = (
        accuracy_score(valid["actual"], valid["predicted"])
        if len(valid) else 0
    )

    print(f"\n{method}")
    print("Valid responses:", len(valid), "/ 100")
    print("Invalid responses:", 100 - len(valid))
    print("Accuracy among valid responses:", round(accuracy, 4))

    if len(valid):
        print(classification_report(
            valid["actual"],
            valid["predicted"],
            labels=sorted(CATEGORIES),
            zero_division=0
        ))

summary = results_df.groupby("method").agg(
    valid_responses=("valid", "sum"),
    invalid_responses=("valid", lambda x: (~x).sum())
).reset_index()

summary.to_csv(
    output_dir / "partD_triage_summary.csv",
    index=False
)

print("\nSaved predictions and summary in reports/")
