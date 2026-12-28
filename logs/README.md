# Logs

These are the logs of our runs on Kaggle with 2 x Tesla T4. The runs behind the submission and the
technical overview were made between 17 and 23 December 2026. The last two directories in the table are reproduction
checks of 28 December.

The console logs are converted from Kaggle's JSON to one line per message (`seconds stream message`); the messages are
unchanged. The other files are exact copies.

| Directory | Run |
|---|---|
| `final/` | Training and fold-0 validation of the submitted model |
| `prediction/` | Prediction of the test set with that model. `test_probabilities.npy` has the shape (1, 7031, 2), in test-file order |
| `reload_check/` | Saved weights loaded again and applied to fold 0 one text at a time, before we submitted: 4,805 of 4,806 labels match |
| `qwen3_without/` | Qwen3-1.7B trained without one language and validated on it |
| `xlmr_without/` | The same for XLM-RoBERTa-large |
| `xlmr_fold0/` | XLM-RoBERTa-large on fold 0, our first submission |
| `xlmr_fold1/` to `xlmr_fold4/` | The same with folds 1 to 4 held out; the five models together made our second submission |
| `reproduction_check/` | This repository run with the submitted weights (way A in the main README) |
| `retraining/` | This repository run from scratch (way B). It did not change the submission |

All training runs of 17 to 23 December had an upper limit on updates (`max_steps`). No Qwen3 run reached it, so
`scripts/train.sh` leaves it out.

In each training run, `run.json` holds the full command-line options and `valid_probabilities.npy` the class
probabilities of the validation texts. The `options` line in a console log lists defaults first and overrides after them,
so the last value counts; `run.json` shows the values that were used.

No text and no gold label is stored here. To recompute the scores, run this from the root of the repository:

```bash
python -m detector.evaluate --train data/2_train.json \
  logs/final logs/xlmr_fold?/ logs/qwen3_without/*/ logs/xlmr_without/*/
```

File paths and notebook names in the logs contain `x406`, our working name for this project.
