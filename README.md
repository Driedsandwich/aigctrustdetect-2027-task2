# AIGCTrustDetect 2027, Task 2: human-written or LLM-generated archaic text?

Reproducibility package of team **unknowingsolver** for
[Task 2 of the AIGCTrustDetect @ COLING 2027 shared tasks](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2)
(final submission: Codabench ID 1155557).
Given one passage in a classical language, the system returns one label: `0` human-written, `1` LLM-generated.

The system is a single Qwen3-1.7B-Base model, fine-tuned with LoRA on the official training file only.
It uses no other data, no retrieval, no hand-written detection rules and no external API.

| Requested material | Where |
|---|---|
| Exact final `prediction.json` | [submission/prediction.json](submission/prediction.json) |
| Reproducible code | [detector/](detector) and [scripts/](scripts), with the steps below |
| Weights behind the submission | Release [weights-v1](https://github.com/Driedsandwich/aigctrustdetect-2027-task2/releases/tag/weights-v1), downloaded by [scripts/fetch_model.sh](scripts/fetch_model.sh) |
| Technical documentation | [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md) |
| Logs of training and threshold selection | [logs/](logs) |
| API logs | Not applicable: the system calls no external API |
| Training data | Official `2_train.json` only, unchanged; [scripts/fetch_data.sh](scripts/fetch_data.sh) downloads and checks it |

## Reproduce the prediction

There are two ways. **A** uses the weights behind our submission; on a Tesla T4 it gave exactly the submitted
labels. **B** trains the model again, which gives a similar but not identical model.

You need Linux, Python 3.12 and about 25 GB of disk. A needs one CUDA GPU; B needs two with 15 GB of memory each.
Run everything from the root of this repository.

```bash
# 1. Environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0
pip install -r requirements.txt

# 2. Official data, downloaded from the organisers and checked by sha256
scripts/fetch_data.sh

# A. Exact reproduction: download our weights (3.4 GB), label the test set (about 25 min on one T4)
scripts/fetch_model.sh
scripts/predict.sh runs/submitted/model

# B. Training from scratch (about 1.5 hours on 2 x T4, plus 10 min of validation), then the same prediction step
scripts/train.sh
scripts/predict.sh
```

`scripts/predict.sh` labels one passage at a time, writes `runs/test/prediction.json` and compares it with
`submission/prediction.json`.

`environment/pip-freeze-linux-cuda.txt` lists every package version of the environment that made the submission.
It also has a few packages that this system does not use.

### What we checked

On 28 December 2026 we ran both ways in a fresh Kaggle environment (2 x Tesla T4). We installed the same packages with
`uv` instead of `pip`, and in A we read the weights from our own Kaggle storage instead of the release.

| Run | Fold-0 macro-F1 | Test labels equal to the submission |
|---|---|---|
| A. Submitted weights | 0.9885 (original run) | 7,031 of 7,031; the probabilities are identical too |
| B. Trained again | 0.9903 | 6,649 of 7,031 (94.6%) |

B used the same data, settings, seed and package versions as the submission. We attribute the difference to GPU training,
which is not deterministic to the last bit in this setup. To check our submitted file, please use A.

## Check the model and threshold selection

This needs steps 1 and 2 above, but no GPU. It recomputes every validation score in the technical overview from the
saved probabilities:

```bash
python -m detector.evaluate --train data/2_train.json \
  logs/final logs/xlmr_fold?/ logs/qwen3_without/*/ logs/xlmr_without/*/
```

`scripts/train.sh "Arabic"` trains without the Arabic texts and validates on the Arabic texts of fold 0. The other
languages work the same way.

## Layout

| Path | What it does |
|---|---|
| `detector/common.py` | Reads the training file, builds group-disjoint folds, applies the training perturbations |
| `detector/train_encoder.py` | LoRA fine-tuning, windowing, validation |
| `detector/predict.py` | Labels a test file one passage at a time |
| `detector/evaluate.py` | Macro-F1 on the validation texts, with and without the threshold shift we rejected |
| `detector/compare.py` | Compares two prediction files row by row |
| `tests/` | Checks on synthetic text (`python -m pytest`) |

The files in `detector/` are a shortened version of the code we ran, with only the options this system uses. We checked
the shortened code against the original in two ways; the check scripts are not included. On the full training file, both
gave identical rows, folds, epoch order and perturbations. On a tiny randomly initialised Qwen3 model trained for a few
steps, both gave identical probabilities and labels.

## Data and licence

This repository contains no text from the competition. Get the data from the
[official repository](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect) and follow its terms: the Task 2
data may be used only for participation in Shared Task 2.

Code: [MIT](LICENSE). The base model, [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base), is released by
its authors under Apache-2.0. Our weights are a fine-tuned version of it, released under the same licence so that the
submission can be verified.
