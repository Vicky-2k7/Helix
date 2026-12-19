# HELIX model card

**Synthetic data · Education only.** Forecast a fictional event in hours (6, 18] from abstract signals available by hour six. Outputs are uncalibrated scores. There is no clinical use, medical advice, operational deployment or decision about actual people.

## Candidates

- Majority predicts the most frequent training class and breaks ties toward zero.
- Logistic regression uses balanced classes and standardized inputs.
- Decision tree uses class balancing, depth four and a minimum of 15 examples per leaf.
- Random forest averages 48 balanced trees with depth six and minimum leaf size eight.

All fitted estimators use seed 42. Configuration choices are fixed in learning.py. Each training fold fits a new imputer and scaler. No medical measurements enter a model.

## Evaluation

Start with chronological admission partitions of 60%, 20% and 20%. Remove ineligible visits, outcome windows ending at or after the next partition's first admission, and later visits for people retained earlier. Within training, three expanding folds add the same timing and person safeguards. Skip unusable folds. Compare mean defined fold F1 at 50%. Select a candidate and threshold using validation. The model remains trained on training visits when scoring the final set.

Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). A zero denominator produces an undefined value. ROC-AUC requires two classes. Ward error rates are hidden when the relevant negative or positive denominator is below 20. The threshold is an educational choice, not a medical recommendation.

Nearest-case comparisons use standardized distances with training medians for missing entries. Sensitivity changes one observed channel mean to the training median and reports the largest absolute score change. Other features stay fixed, which can create unrealistic combinations. This does not establish causality or guarantee fairness.

## Reference run

Seed 42 retained 1,290 training, 374 validation and 368 final visits. In the isolated validation lab, ordinary logistic regression produced ROC-AUC 0.735. The deliberately invalid comparison received the true future outcome as an input and scored 1.000. No final result is preselected for a new user. Performance is specific to the synthetic generator.
