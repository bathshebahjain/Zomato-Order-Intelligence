# Part D – Task 1: Prompt-Engineered Ticket Triage

## Objective
Classify customer support tickets into six categories using zero-shot and few-shot prompting.

## Dataset
- Total tickets: 600
- Evaluation sample: 100
- Sampling method: random_state=42
- Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item

## Model and Configuration
- Model: Qwen2.5-0.5B-Instruct
- Decoding: Greedy decoding (do_sample=False)
- Maximum new tokens: 80
- Output format: JSON
- Invalid or unparsable responses counted as errors.

## Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Valid responses | 100 | 100 |
| Invalid responses | 0 | 0 |
| Accuracy | 0.27 | 0.77 |
| Macro F1-score | 0.19 | 0.75 |
| Weighted F1-score | 0.19 | 0.76 |

## Few-shot Classification Results

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Account | 1.00 | 0.46 | 0.63 |
| Delivery delay | 0.88 | 0.78 | 0.82 |
| Food quality | 1.00 | 0.40 | 0.57 |
| Payment failure | 0.82 | 1.00 | 0.90 |
| Refund | 1.00 | 0.92 | 0.96 |
| Wrong item | 0.50 | 0.89 | 0.64 |

## Conclusion
Few-shot prompting performed better than zero-shot prompting. Accuracy increased from 27% to 77%, an improvement of 50 percentage points. All 200 model responses were valid JSON responses.

## Generated Files
- prompts/triage_zero_shot.txt
- prompts/triage_few_shot.txt
- scripts/partD_ticket_triage.py
- reports/partD_triage_predictions.csv
- reports/partD_triage_summary.csv
