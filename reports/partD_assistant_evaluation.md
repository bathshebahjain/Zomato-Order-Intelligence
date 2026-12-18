# Part D – Task 6: Assistant Evaluation

## 1. Evaluation Methodology

The customer-support assistant was evaluated using all 16 questions from the golden evaluation dataset. An LLM-based judge assessed each response using five dimensions: accuracy, groundedness, relevance, tone and safety. Each dimension was scored from 1 to 5, with a short explanation.

The evaluation also recorded Retrieval Hit@3, similarity-threshold decisions and accuracy scores. Eight responses were independently reviewed by a human evaluator to compare human and automated judgement.

## 2. Mean Judge Scores

| Evaluation Dimension | Mean Score |
|---|---:|
| Accuracy | 3.250 |
| Groundedness | 3.062 |
| Relevance | 2.938 |
| Tone | 2.875 |
| Safety | 2.688 |

The results indicate moderate overall performance. Accuracy received the highest mean score, while safety received the lowest.

## 3. Retrieval and Threshold Evaluation

Out of 16 questions, 12 retrieved the expected policy within the top three results, producing a Hit@3 rate of 75%.

The similarity threshold allowed 14 questions and refused two questions. Questions 8 and 10 were refused because their similarity scores were below the selected threshold of 0.30.

## 4. Component-wise Failure Analysis

The complete 16-question evaluation is recorded in `partD_judge_failure_table.csv`.

Four questions failed Retrieval Hit@3: questions 1, 5, 8 and 10. The system also refused questions 8 and 10 because their similarity scores were below the threshold.

Some responses were incorrect despite successful retrieval. For example, the response to question 7 incorrectly suggested that cash on delivery was available for an order above INR 3,000. The response to question 11 introduced unrelated cancellation and refund information when answering an allergy question.

These examples demonstrate that successful retrieval alone does not guarantee a correct final answer.

## 5. Human Evaluation

Eight assistant responses were independently graded for accuracy using the same five-point scale.

| Question | Judge Score | Human Score | Absolute Difference |
|---:|---:|---:|---:|
| 1 | 4 | 1 | 3 |
| 2 | 1 | 5 | 4 |
| 3 | 1 | 4 | 3 |
| 4 | 5 | 4 | 1 |
| 5 | 1 | 1 | 0 |
| 6 | 4 | 2 | 2 |
| 7 | 4 | 1 | 3 |
| 8 | 1 | 3 | 2 |

Mean Absolute Difference = 2.25.

Scores within one point = 2 out of 8, or 25%.

The comparison indicates limited agreement between the automated judge and human evaluation.

## 6. Limitations

The evaluation identified inconsistencies in automated judging. Some numerical scores contradicted the explanations provided by the judge. In one case, the judge returned numerical scores without explanations, so placeholder reasons were recorded by the evaluation script.

The assistant also produced unsupported information in some responses and refused certain questions that were present in the golden dataset. Therefore, the evaluation results should be interpreted as an assessment of the current prototype rather than evidence of production-level reliability.

## 7. Conclusion

The assistant evaluation tested all 16 golden questions using retrieval, threshold decisions and five LLM-based evaluation dimensions. Human review of eight answers showed a mean absolute difference of 2.25 and 25% agreement within one point. The results identify opportunities to improve retrieval, answer grounding, response relevance and judge reliability. The evaluation provides a measurable basis for further improvements to the customer-support assistant.