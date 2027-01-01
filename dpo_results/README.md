# Day 60 — DPO learnings

Single-seed experiment from the Day 56 masked SFT checkpoint.

| Beta | Step-0 loss | Val accuracy | Chosen log-ratio | Rejected log-ratio | Gap | Drift | Length test |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.6931 | 75.0% | -5.8117 | -8.9563 | 3.1446 | 1.0960 | 100.0% |
| 0.5 | 0.6931 | 62.5% | -0.6180 | -2.9093 | 2.2913 | 0.3578 | 75.0% |
| 2.0 | 0.6931 | 62.5% | 0.4774 | -0.9577 | 1.4350 | 0.2207 | 50.0% |

## Learnings
- Identical initial policies and references give log(2) loss.
- DPO optimizes a difference of log-ratios, not the chosen probability alone.
- Drift is a per-token reference-relative proxy, not KL divergence.
- The length test compares short correct answers against long wrong answers.
- Beta comparisons use the same seed, checkpoint, update count and learning rate.
- A tiny validation set is diagnostic; these results do not establish generalization.

## Compare with predictions

### Beta 0.1
- Chosen log-ratio direction: negative.
- Gap after four steps: 4.8864.
- Predictions: {"validation_accuracy": 0.625, "drift": "largest of the three (tentative)", "length_test_correct_out_of_4": 2, "chosen_log_ratio_direction": "positive", "rejected_log_ratio_direction": "negative", "rough_drift_prediction_nats_per_token": 0.2}
- What is 9 + 4? → '\n6' (stopped: True)
- What is the capital of Italy? → '\nRome.' (stopped: True)
- What does a keyboard do? → '\nA key.' (stopped: True)
### Beta 0.5
- Chosen log-ratio direction: negative.
- Gap after four steps: 4.8858.
- Predictions: {"validation_accuracy": 0.75, "drift": "intermediate (tentative)", "length_test_correct_out_of_4": 3, "chosen_log_ratio_direction": "positive", "rejected_log_ratio_direction": "negative", "rough_drift_prediction_nats_per_token": 0.1}
- What is 9 + 4? → '\n6' (stopped: True)
- What is the capital of Italy? → '\nRome.' (stopped: True)
- What does a keyboard do? → '\nA key.' (stopped: True)
### Beta 2.0
- Chosen log-ratio direction: positive.
- Gap after four steps: 4.8744.
- Predictions: {"validation_accuracy": 0.625, "drift": "smallest of the three (tentative)", "length_test_correct_out_of_4": 2, "chosen_log_ratio_direction": "positive but smaller", "rejected_log_ratio_direction": "negative", "rough_drift_prediction_nats_per_token": 0.05}
- What is 9 + 4? → '\n9' (stopped: True)
- What is the capital of Italy? → '\nRome.' (stopped: True)
- What does a keyboard do? → '\nA keyboard.' (stopped: True)

## My conclusions
- Which beta performed best on validation? Why might that differ from the length test?
- Did the chosen log-ratio rise, or did the rejected log-ratio fall faster?
- Did my drift prediction match? Compare against prediction_before_run.json.
