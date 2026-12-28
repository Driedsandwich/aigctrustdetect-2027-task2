# Technical overview

Team `unknowingsolver`, AIGCTrustDetect @ COLING 2027, Task 2.
Final submission: Codabench ID 1155557, competition 19021.

## Method in brief

The task is to label one classical or archaic passage as human-written (0) or LLM-generated (1).
We fine-tune Qwen3-1.7B-Base with LoRA as a two-way sequence classifier, on the official training file only.
One model makes the prediction. There is no ensemble, no hand-written detection rule, no retrieval and no external API.
The label is the class with the higher probability. We tested one threshold shift and rejected it.

## Data

**Source.** The official `2_train.json` has 20,000 pairs built from 4,000 human passages, each paired with texts
from five LLMs. We keep each human passage once, which gives 24,000 texts: 4,000 human and 20,000 generated.
No other text was used. The only external component is the public pretrained model.

**Split.** A human passage and its five generated texts form one group. The MD5 hash of the human passage, taken
modulo 5, assigns the group to one of five folds, so a group never crosses the split. The submitted model trains on folds 1 to 4
(19,194 texts) and is validated on fold 0 (4,806 texts).

**Balance.** In each epoch every human passage appears once, together with one of its five generated texts drawn at
random. An epoch therefore has 6,398 texts, half human and half generated.

**Perturbations.** To make the model rely less on exact spelling, spacing and sentence order, each training text is
perturbed with probability 0.5 each time it is read. One of three operations is chosen uniformly, and the label is kept.
We did not measure the effect of this step on its own.

- edits to up to 5% of the characters: each edit puts in a look-alike from a fixed table or swaps two neighbours;
- each whitespace run, and each punctuation mark in a fixed table, goes through a random replacement with
  probability 0.3, for example a comma by its full-width form;
- the sentences are shuffled.

An operation can leave a text unchanged, for example when it has only one sentence.

All perturbed texts are made during training from official training texts, with a fixed random seed. The code in
`detector/common.py` is the complete record of this augmentation.

## Model and training

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B-Base`, revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Head | linear, two outputs, on the last non-padding token |
| LoRA | rank 16, alpha 32, dropout 0.05, on the query, key, value, output, gate, up and down projections |
| Trained parameters | 17,436,672 of 1,738,015,744 |
| Input | one window per text and epoch, at a random position; its length is drawn between 128 tokens and the text length, at most 512; shorter texts are used whole |
| Optimiser | AdamW, weight decay 0.01 (PyTorch default), learning rate 2e-4, linear warm-up over 6% of updates, then linear decay towards zero |
| Batch | 32 texts per update (two micro-batches of 16; the last update of an epoch is smaller), gradient norm clipped at 1.0 |
| Length | 3 epochs, 600 updates, final weights, no early stopping |
| Precision, seed | 16-bit mixed precision, seed 42 |
| Hardware | 2 x Tesla T4, 83 minutes |

## Inference

Each passage is processed on its own.

1. Tokenise the whole passage. If it has more than 512 tokens, take three windows of 512 tokens: the first, the last
   and the one centred between them. Otherwise use the whole passage.
2. Compute class probabilities for each window with softmax and average them over the windows.
3. Return the class with the higher probability.

Nothing is computed across test passages, and the language field of the test file is not an input.

## How the system was chosen

All comparisons below use the official training data. `python -m detector.evaluate` recomputes every number from the
probabilities saved in `logs/`.

**Unseen languages.** Our first two submissions used XLM-RoBERTa-large: one model, then the mean of five models, one
per fold. The single model scored 0.9856 on fold 0, but fold 0 has the same four languages as the training texts. To
imitate an unseen language, we removed one language from training and validated on the fold-0 texts of that language.

| Language removed | Texts (human) | XLM-RoBERTa-large | Qwen3-1.7B, LoRA |
|---|---|---|---|
| Ancient Greek | 1,224 (204) | 0.3527 | **0.9466** |
| Arabic | 1,164 (194) | 0.3089 | **0.5477** |
| Classical Chinese | 1,200 (200) | 0.6674 | **0.7860** |
| Latin | 1,218 (203) | 0.7514 | **0.9955** |
| None (fold 0, all four languages) | 4,806 (801) | 0.9856 | **0.9885** |

Scores are macro-F1. The two columns compare two training recipes, not only two base models. The Qwen3 runs use LoRA,
perturbations, warm-up, decay and a learning rate of 2e-4. The XLM-RoBERTa runs use full fine-tuning at a constant 1e-5
without perturbations. The last row also differs in length: 1,000 updates for XLM-RoBERTa, 600 for Qwen3.

**Rule for replacing the model.** We had first tried Qwen3-1.7B with this LoRA recipe in Task 1, on the Task 1 training
data, after our Task 1 development score fell below our validation score. It did better there on languages left out of
training, so we tested it here. No Task 1 text was used to train the Task 2 model.

Before running Qwen3 on Task 2 data we fixed two conditions: it had to beat XLM-RoBERTa-large by at least 0.10 on both
Ancient Greek and Arabic, and reach at least 0.97 on fold 0. It met both, and it became our third and
final submission, with the plain argmax. The Classical Chinese and Latin runs of Qwen3 finished after that submission.
They served only to decide on the threshold shift below.

**Threshold selection.** We tested one alternative to the plain argmax. Training uses one generated text per human
text, while the official file has five, so we considered adding log(5) to the log-odds of the generated class. That
value follows from the class ratio and was not searched. On XLM-RoBERTa-large the same shift had helped two languages and
hurt the other two. We fixed the acceptance rule after the Ancient Greek and Arabic results of Qwen3, and before its
results on fold 0 and the other two languages: the shift must not lower macro-F1 by more than 0.005 on Classical
Chinese, Latin or fold 0.

| Qwen3 run | argmax (used) | with log(5) |
|---|---|---|
| Ancient Greek removed | 0.9466 | 0.9771 |
| Arabic removed | 0.5477 | 0.6098 |
| Classical Chinese removed | 0.7860 | 0.7576 |
| Latin removed | 0.9955 | 0.9895 |
| Fold 0 | 0.9885 | 0.9899 |

The shift lowered the score by 0.028 on Classical Chinese and 0.006 on Latin. It failed the rule, so we did not replace
the submission, which already used the plain argmax. No other value was
considered for the submission.

**Not covered here.** Earlier experiments with XLM-RoBERTa-base and with feature-based classifiers never entered a
submission, and this repository does not include them.

## Use of the test file

The text of the test passages was used only to predict their labels. It was not used for training, pseudo-labels,
threshold setting or model selection. We counted the predicted labels to check that each file was well formed, and
counted how many labels differed between our submissions. We did not use these counts to change the system.

One fact about the test file did influence our work. Its language field shows that 1,943 of the 7,031 passages are in
Sanskrit, which the training file does not contain. Seeing this led us to run the language-removal experiments above.
The experiments themselves, and the decision to accept the model for Task 2, use the Task 2 training data only.

## Limits

- Sanskrit could not be validated, because the training file has none.
- Performance on an unseen language varies widely, from 0.55 (Arabic) to 0.996 (Latin).
- Fold 0 was used to accept the model, so 0.9885 is likely to be optimistic for new data. Qwen3 was validated on fold 0
  only. With XLM-RoBERTa-large the five folds ranged from 0.9445 to 0.9858, and fold 0 (0.9856) was near the top.
- Training is not deterministic to the last bit in our setup. When we trained the same configuration again, fold-0
  macro-F1 was 0.9903 instead of 0.9885, but 382 of the 7,031 test labels (5.4%) changed. We did not train other seeds.

## Use of AI tools

AI assistants were used to write code and to draft this document. The detector itself calls no external API in training
or in prediction, so there are no API logs.
