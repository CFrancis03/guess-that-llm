# Name That LLM: Which Model Wrote This Passage?

**Author:** Colton Francis · CSCI 490-B9 Deep Learning, NIU, Fall 2026

**AI tool use:** Claude (claude.ai) helped draft this README and write the scripts. I chose the task, split, models and Level 3 question, and ran the scripts myself. *Progress report:* Claude Code wrote `level1_name_that_llm.py` (MLP and BiLSTM), `bootstrap.py`, `summarize_results.py`, `plot_curves.py` and `run_on_colab.ipynb`, and drafted section 7. *Presentation:* Claude Code wrote `level2_qwen_name_that_llm.py`, `level2_name_that_llm.py`, the Colab notebooks and the slide deck, and drafted section 8. *Final report:* Claude Code wrote the Level 3 scripts (`level3_name_that_llm.py`, `level3_punct_stats.py`, `level3_qwen_name_that_llm.py`), the report scripts in `report/` and drafted `report.pdf` and section 9; I read and edited the text, and asked ChatGPT (OpenAI) to review a draft of the report. I ran every experiment on Colab and checked the numbers in this README against the files in `results/`.

## 1. Task

Input: a 40–250 word passage written by an LLM. Output: which of 18 models wrote it (from OpenAI, Google, Anthropic, Qwen, ZAI and Moonshot AI).

**Example** (prompt `p090`): *Beneath a ferocious sky warped by monstrous gravity, the neutron star’s crust endures unimaginable torment. Here, atomic lattices violently collapse, fusing electrons and protons into an incomprehensibly dense nuclear fluid where a thimbleful outweighs mountains. Spacetime bends savagely backward, warping escaping light into grotesque halos, while the crushing pressure arrests time itself in a silent, suffocating cosmic anvil.*
**Label:** `gemini-3.8-flash`

## 2. Motivation

Knowing which model wrote a text helps check whether a service runs the model it claims and trace where generated content came from. It is hard because the passages are short, all models answer the same prompts, and models from the same lab sound alike. Guessing gives only 5.6%.

## 3. Data

**Source:** [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) on Kaggle, `train.csv` only (the test labels are hidden): 2,699 passages, 150 prompts, 150 passages per model (149 for `claude-fable-5`). License: CC BY-SA 4.0. The competition rules allow use in a course project: the data is released under CC BY-SA 4.0, which allows use and adaptation, including for coursework, as long as the source is credited (done here and under "Data source"). The data is not committed, so that it is only obtained from Kaggle after accepting the competition rules.

**Split:** by `prompt_id` with a fixed seed (`nll_data.py`): 100 / 25 / 25 prompts = 1,799 / 450 / 450 passages. All answers to a prompt stay in one split, so the model is always tested on new prompts. I choose on validation and use test once.

| Model | Lab | Train | Validation | Test |
|---|---|---:|---:|---:|
| claude-fable-5 | Anthropic | 99 | 25 | 25 |
| claude-opus-4-6 | Anthropic | 100 | 25 | 25 |
| claude-opus-4-8 | Anthropic | 100 | 25 | 25 |
| claude-opus-5 | Anthropic | 100 | 25 | 25 |
| claude-sonnet-5 | Anthropic | 100 | 25 | 25 |
| gemini-3.1-pro-preview | Google | 100 | 25 | 25 |
| gemini-3.6-flash | Google | 100 | 25 | 25 |
| gemini-3.7-flash | Google | 100 | 25 | 25 |
| gemini-3.8-flash | Google | 100 | 25 | 25 |
| kimi-k3 | Moonshot AI | 100 | 25 | 25 |
| gpt-5.5 | OpenAI | 100 | 25 | 25 |
| gpt-5.6-luna | OpenAI | 100 | 25 | 25 |
| gpt-5.6-sol | OpenAI | 100 | 25 | 25 |
| gpt-5.6-terra | OpenAI | 100 | 25 | 25 |
| gpt-6-astra | OpenAI | 100 | 25 | 25 |
| qwen3.8-max | Qwen | 100 | 25 | 25 |
| glm-5.3 | ZAI | 100 | 25 | 25 |
| glm-5.3-flash | ZAI | 100 | 25 | 25 |
| **Total** | | 1,799 | 450 | 450 |

Samples: [samples.md](samples.md). **What I noticed:** every passage is one paragraph with no formatting, so formatting can't give a model away. Punctuation can: Claude and GLM use em dashes (—) in most passages, Gemini and Qwen almost never.

## 4. Method

**Level 0** (from `results/level0_name_that_llm_*.json`):

| Model | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|
| TF-IDF character n-grams + logistic regression | 0.264 | 0.298 |

It names the right lab 64.2% of the time on validation, but the right model only 26.4%: telling models from the same lab apart is the hard part.

**Plan:**

| Level | Model | Expected validation balanced accuracy |
|---|---|---:|
| 1 | MLP on TF-IDF features, compared with a BiLSTM | 0.30 |
| 2 | Fine-tuned DistilRoBERTa | 0.38 |
| 3 | Level 3 question, below | – |

**Level 3 question:** Can models from the same lab be told apart, and what gives them away: punctuation, word choice or word order? I will compare model-level and lab-level accuracy, check whether errors stay within a lab, and measure how much accuracy drops when I remove punctuation or shuffle word order. I run each ablation two ways: (a) **test time only**, where the trained model sees altered validation/test passages, to show what it relies on; and (b) **retrained**, where train, validation and test are all altered and the model is retrained, to show how much signal is left without that cue.

## 5. Evaluation

Main metric: **balanced accuracy**, because every model should count equally and it is the competition's metric. I also report accuracy, macro-F1 and the confusion matrix. Choices are made on validation; test is used once. The test set is small (25 prompts), so I run 3 seeds and report a 95% bootstrap interval for balanced accuracy that resamples prompts (1,000 resamples, `bootstrap.py`). Success means clearly beating Level 0 and answering the Level 3 question with evidence.

## 6. Plan

| Week | What I will do |
|---|---|
| 11/2 – 11/8 | Split, data check, Level 0, proposal |
| 11/9 – 11/15 | Level 1: MLP and BiLSTM |
| 11/16 – 11/22 | Finish Level 1 with 3 seeds (progress report 11/19) |
| 11/23 – 11/29 | Level 2: fine-tune DistilRoBERTa |
| 11/30 – 12/3 | Level 3 tests; presentation (Level 2) |

## 7. Progress report

### Results

Balanced accuracy; Levels 1 and 2 are the mean ± standard deviation over seeds 0, 1, 2. Every number comes from the files listed in `results/` (`python summarize_results.py level1_mlp level1_bilstm level2_Qwen3-0.6B-Base_final level2_distilroberta-base_final` prints them).

| Level | Model | Validation | Test | Results files |
|---|---|---:|---:|---|
| 0 | TF-IDF char n-grams + logistic regression | 0.264 | 0.298 | `level0_name_that_llm_{val,test}.json` |
| 1 | **MLP on TF-IDF char n-grams** | **0.276 ± 0.007** | **0.300 ± 0.003** | `level1_mlp_seed{0,1,2}_{val,test}.json` |
| 1 | BiLSTM on word + punctuation tokens | 0.201 ± 0.007 | 0.191 ± 0.005 | `level1_bilstm_seed{0,1,2}_{val,test}.json` |
| 2 | **Qwen3-0.6B-Base + LoRA** | **0.310 ± 0.007** | **0.350 ± 0.028** | `level2_Qwen3-0.6B-Base_final_seed{0,1,2}_{val,test}.json` |
| 2 | DistilRoBERTa, full fine-tune | 0.283 ± 0.010 | 0.279 ± 0.002 | `level2_distilroberta-base_final_seed{0,1,2}_{val,test}.json` |

| Level | Model | Lab accuracy (val / test) | Macro-F1 (val / test) |
|---|---|---:|---:|
| 0 | TF-IDF + logistic regression | 0.642 / 0.633 | 0.260 / 0.288 |
| 1 | MLP | 0.642 / 0.644 | 0.271 / 0.291 |
| 1 | BiLSTM | 0.556 / 0.560 | 0.161 / 0.153 |
| 2 | Qwen3-0.6B-Base + LoRA | 0.676 / 0.696 | 0.303 / 0.341 |
| 2 | DistilRoBERTa | 0.688 / 0.678 | 0.267 / 0.265 |

The 95% bootstrap interval over prompts is about ±0.03 for one model (Level 0 validation: 0.264 [0.231, 0.300]; MLP seed 0 validation: 0.282 [0.251, 0.313]), so Level 0 and the MLP are within noise of each other.

**Level 2 (for the presentation).** I fine-tuned Qwen3-0.6B-Base with LoRA (base frozen; adapters and a new classification head trained; learning rate 2e-4, 3 epochs) and, for comparison, DistilRoBERTa in full. Qwen is the best model so far: +0.034 over the MLP on validation and +0.050 on test, although the bootstrap intervals still overlap, and below the 0.38 I expected. DistilRoBERTa only ties Level 1. Settings, the comparison and the error analysis are in section 8.

*Note on the run:* I ran the final setting twice with the same seeds and no change in settings, because the first run did not keep its files. GPU training is not bit-exact, so the first run printed slightly different numbers (MLP 0.270 / 0.296, BiLSTM 0.199 / 0.182 on validation / test). The table uses the second run, whose files are committed.

### (a) What I built

Two neural models, both trained from scratch with `level1_name_that_llm.py` (AdamW, learning rate 1e-3, weight decay 0.01, batch 64, cross-entropy, 30 epochs, seeds fixed):

- **MLP:** the same character 2–5-gram TF-IDF features as Level 0 (top 50,000 features, fit on train only) → dropout 0.2 → linear 256 → ReLU → dropout 0.5 → linear 18. 12.8 M parameters (12,804,882), almost all in the first layer.
- **BiLSTM:** lowercased word and punctuation tokens (punctuation such as "—" is its own token; words seen once in train become UNK; at most 300 tokens) → 100-d embeddings learned from scratch → bidirectional LSTM, 128 units per direction → max-pool over tokens → dropout 0.5 → linear 18. 1.24 M parameters (1,243,446), 1.0 M of them in the embeddings of about 10,000 words.

**Chosen on validation:** the epoch. After each epoch I compute validation balanced accuracy and keep the best epoch (MLP: 17, 11, 7 for seeds 0, 1, 2; BiLSTM: 26, 26, 24). The other settings are the script defaults, fixed before the test run.

**Validation-only experiments after the test run** (seed 0, validation only, so they could not change the final setting): MLP with 512 hidden units 0.273, MLP with learning rate 3e-4 0.273 (default: 0.282); BiLSTM with 60 epochs 0.218, best epoch 57 (default: 0.196). Files: `level1_mlp_h512_*`, `level1_mlp_lr3e-4_*`, `level1_bilstm_e60_*`.

### (b) How it compares

- **Against Level 0:** the MLP ties Level 0 (0.276 vs 0.264 on validation, 0.300 vs 0.298 on test); the difference is well inside the ±0.03 bootstrap interval. The BiLSTM is clearly worse (0.201 / 0.191).
- **Against the proposal:** I expected 0.30 on validation for Level 1. The MLP is 2 points short; the BiLSTM is 10 points short.
- **Past the average (MLP, confusion matrices summed over the three seeds):** the lab is easy and the model inside the lab is hard. The MLP names the right lab 64% of the time but the right model only 28%. About half of its errors stay inside the right lab (51% on validation, 49% on test; Level 0: 51%). Recall per model on validation ranges from 0.05 (`claude-fable-5`) and 0.13 (`gpt-5.5`) to 0.48 (`gemini-3.1-pro-preview`) and 0.52 (`gemini-3.7-flash`). The most frequent confusions on validation are siblings — `gemini-3.8-flash` → `gemini-3.7-flash` (33 of 75), `claude-sonnet-5` → `claude-opus-4-6` (23), `gpt-6-astra` → `gpt-5.6-luna` (20) — with one exception across labs: `claude-fable-5` → `glm-5.3-flash` (22) and → `glm-5.3` (21). Claude and GLM are the two families that use em dashes most (section 3), which fits a model that leans on punctuation.
- **BiLSTM:** it mostly predicts a few models (recall 0.67 for `gemini-3.1-pro-preview`, below 0.10 for 8 of 18 models on validation), and its lab accuracy falls to 56%.

![Training curves, MLP seed 0](figures/level1_mlp_seed0_curves.png)

The figure shows training and validation loss (left) and validation balanced accuracy (right) per epoch for the MLP, seed 0. Training loss falls to almost 0 (0.02), while validation loss is lowest at epoch 12 (2.08) and then rises: the MLP overfits. Validation balanced accuracy reaches Level 0 by epoch 6, moves between 0.25 and 0.28 up to epoch 17 (the kept epoch, 0.282), and then drifts down to about 0.25.

### (c) What works, what does not

- **Character n-grams carry the signal.** A hidden layer on top of them (MLP) adds about one point over logistic regression, within noise: with 1,799 passages and 50,000 features the extra capacity memorizes the training set (training loss near 0). A wider layer (512) or a lower learning rate did not help either. The limit is the features and the amount of data, not the classifier.
- **Learning words from scratch does not work with 100 passages per model.** The BiLSTM must learn about 10,000 word embeddings from 1,799 passages. Its best epochs are late (24–26 of 30), and 60 epochs raised validation only to 0.218, still far below the MLP. It also lowercases the text and drops rare words, which throws away cues the character n-grams keep.
- **What did not help:** a hidden layer over TF-IDF (tie), a wider hidden layer, a lower learning rate, a word-level BiLSTM, and training the BiLSTM twice as long.

### (d) What I will change

- **Level 2:** a pretrained model, which already knows English and only has to learn the style differences — the thing the BiLSTM could not learn from 1,799 passages. Main model: **Qwen3-0.6B-Base fine-tuned with LoRA** (base frozen in fp16, adapters and classification head trained), with **DistilRoBERTa** (`level2_name_that_llm.py`, full fine-tune) as a smaller comparison. Both keep case and punctuation. Same protocol: learning rate and epochs chosen on validation, three seeds, test once.
- **Level 3 question (sharpened by Level 1):** Level 1 shows the lab is easy (64%) and the model inside the lab is hard (28%), and that Claude passages are confused with GLM, the other em-dash family. *Which cues separate models inside one lab: punctuation, word choice or word order?* I will (1) measure the share of errors inside the right lab and the hardest sibling pairs, (2) compare a lab-then-model classifier with the flat one, and (3) run three ablations — remove punctuation, shuffle word order, keep only punctuation — both at test time only and retrained, reporting model-level and lab-level balanced accuracy with bootstrap intervals on validation.

## 8. Level 2 (presentation)

### Results

Balanced accuracy, mean ± standard deviation over seeds 0, 1, 2 (`python summarize_results.py level2_Qwen3-0.6B-Base_final level2_distilroberta-base_final`).

| Level | Model | Validation | Test | Right lab (val / test) | Results files |
|---|---|---:|---:|---:|---|
| 1 | MLP on TF-IDF (best Level 1) | 0.276 ± 0.007 | 0.300 ± 0.003 | 0.642 / 0.644 | `level1_mlp_seed{0,1,2}_{val,test}.json` |
| 2 | **Qwen3-0.6B-Base + LoRA** | **0.310 ± 0.007** | **0.350 ± 0.028** | 0.676 / 0.696 | `level2_Qwen3-0.6B-Base_final_seed{0,1,2}_{val,test}.json` |
| 2 | DistilRoBERTa, full fine-tune | 0.283 ± 0.010 | 0.279 ± 0.002 | 0.688 / 0.678 | `level2_distilroberta-base_final_seed{0,1,2}_{val,test}.json` |

### What I built

- **Qwen3-0.6B-Base + LoRA** (`level2_qwen_name_that_llm.py`): the pretrained base model is frozen in fp16; LoRA adapters (rank 16, alpha 32, dropout 0.05) on every linear layer and a new 18-way classification head are trained. AdamW, learning rate 2e-4, weight decay 0.01, batch 8, 3 epochs with 10% linear warm-up, at most 384 tokens. The tokenizer keeps case and punctuation.
- **DistilRoBERTa** (`level2_name_that_llm.py`): full fine-tune, learning rate 5e-5, batch 16, 6 epochs, at most 384 tokens.
- **Chosen on validation:** the epoch (Qwen: 3, 3, 3; DistilRoBERTa: 5, 6, 6). Before the final runs I checked each model once on validation with seed 0 (Qwen 0.313, DistilRoBERTa 0.278; `level2_*_seed0_val.json`). I did not try other learning rates.

### How it compares

- **Qwen is the best model so far on both splits:** +0.034 over the MLP on validation and +0.050 on test. The bootstrap intervals over prompts still overlap (validation: Qwen 0.270–0.352, MLP 0.246–0.312; test: Qwen 0.316–0.383, MLP 0.270–0.334; averaged over seeds), so the gain is likely but not certain. It is below the 0.38 I expected.
- **DistilRoBERTa ties Level 1** (0.283 / 0.279), so pretraining alone is not enough: the larger pretrained model is what helps.
- **The lab is still easier than the model:** Qwen names the right lab 68% of the time on validation, and 53% of its errors stay inside the right lab. The most frequent confusions on validation are siblings — `gemini-3.7-flash` → `gemini-3.8-flash` (23 of 75), `gpt-5.6-terra` → `gpt-5.6-luna` (22), `gemini-3.8-flash` → `gemini-3.7-flash` (22), `glm-5.3` → `glm-5.3-flash` (21) — and again `claude-fable-5` → `glm-5.3-flash` (19).
- **Next:** every Qwen seed kept its last epoch (3 of 3), so more epochs may help; that is the first thing to try on validation. Qwen is also one of the 18 classes, which I will check in Level 3.

## 9. Final results and Level 3

The full write-up is [`report.pdf`](report.pdf) (source in `report/`).

### All levels

Balanced accuracy; Levels 1 and 2 are the mean ± standard deviation over seeds 0, 1, 2. A random guess gets 0.056.

| Level | Model | Validation | Test | Results files |
|---|---|---:|---:|---|
| 0 | TF-IDF char n-grams + logistic regression | 0.264 | 0.298 | `level0_name_that_llm_{val,test}.json` |
| 1 | MLP on TF-IDF char n-grams | 0.276 ± 0.007 | 0.300 ± 0.003 | `level1_mlp_seed{0,1,2}_{val,test}.json` |
| 1 | BiLSTM on word + punctuation tokens | 0.201 ± 0.007 | 0.191 ± 0.005 | `level1_bilstm_seed{0,1,2}_{val,test}.json` |
| 2 | DistilRoBERTa, full fine-tune | 0.283 ± 0.010 | 0.279 ± 0.002 | `level2_distilroberta-base_final_seed{0,1,2}_{val,test}.json` |
| 2 | **Qwen3-0.6B-Base + LoRA** | **0.310 ± 0.007** | **0.350 ± 0.028** | `level2_Qwen3-0.6B-Base_final_seed{0,1,2}_{val,test}.json` |
| 3 | Level 0 without punctuation (retrained) | 0.260 | 0.269 | `level3_no_punct_retrained_{val,test}.json` |
| 3 | Level 0 with punctuation only (retrained) | 0.182 | 0.193 | `level3_punct_only_retrained_{val,test}.json` |

### Level 3: is punctuation what gives a model away?

**Question.** How much of the signal that identifies the model is in its punctuation? My proposal asked about three cues (punctuation, word choice, word order). I narrowed it to punctuation: a Level 3 question should be one comparison, and word order cannot be measured with Level 0, whose n-grams never cross a word boundary (the "words shuffled" row below confirms it: the scores do not change at all).

**Setup.** Same model (Level 0), same split, one thing changed: the text. *No punctuation*: every character that is not a letter, digit or space becomes a space. *Punctuation only*: every word becomes `x` ("The rain, at last, stopped." → "x x, x x, x."). Each is run *retrained* (train, validation and test all changed: how much signal is left) and at *test time only* (the full-text model sees changed passages: what the trained model relies on). Level 0 is deterministic, so the intervals are 95% bootstrap intervals over prompts; Δ is the difference to the full text with a paired interval. From `results/level3_*.json` (`python level3_name_that_llm.py`):

| Text | Mode | Validation | Δ validation | Test | Δ test | Right lab (val) |
|---|---|---:|---:|---:|---:|---:|
| Full text (= Level 0) | – | 0.264 [0.231, 0.300] | – | 0.298 [0.267, 0.331] | – | 0.642 |
| No punctuation | retrained | 0.260 [0.229, 0.296] | -0.004 [-0.029, +0.020] | 0.269 [0.240, 0.298] | -0.029 [-0.053, -0.004] | 0.622 |
| No punctuation | test time only | 0.251 [0.220, 0.287] | -0.013 [-0.044, +0.018] | 0.260 [0.233, 0.287] | -0.038 [-0.058, -0.020] | 0.600 |
| Punctuation only | retrained | 0.182 [0.151, 0.216] | -0.082 [-0.140, -0.033] | 0.193 [0.162, 0.224] | -0.104 [-0.153, -0.058] | 0.524 |
| Punctuation only | test time only | 0.060 [0.056, 0.067] | -0.204 [-0.242, -0.171] | 0.060 [0.056, 0.067] | -0.238 [-0.269, -0.209] | 0.282 |
| Words shuffled | test time only | 0.264 [0.231, 0.300] | +0.000 [+0.000, +0.000] | 0.298 [0.267, 0.331] | +0.000 [+0.000, +0.000] | 0.642 |

The three retrained models have 54,267, 41,091 and 483 features.

**Answer.** No. Punctuation alone carries real signal (0.182 / 0.193 with only 483 features, and the right lab 52% of the time on validation), but it is redundant with the words: removing it costs between 0.00 and 0.04 in balanced accuracy. On validation that loss is within noise; on test it is small but its interval excludes zero. Retrained without punctuation, the classifier keeps most of its accuracy.

**The Claude–GLM confusion persists without punctuation.** In section 7 I guessed that `claude-fable-5` is mistaken for GLM because both use em dashes. Without punctuation the retrained model still predicts GLM for 11 of the 25 `claude-fable-5` validation passages (full text: 10). With 25 passages this is a small sample, but it does not support that guess.

**A sequence model reacts very differently (validation only).** I trained Qwen3-0.6B + LoRA again with the Level 2 settings (its weights had not been saved) and scored it on changed validation passages at test time; the test set was not used. Mean ± sd over seeds 0, 1, 2, from `results/level3_qwen_*.json` (`python level3_qwen_name_that_llm.py`):

| Text (test time only) | Validation | Δ to full text | Right lab |
|---|---:|---:|---:|
| Full text | 0.317 ± 0.006 | – | 0.679 |
| No punctuation | 0.114 ± 0.019 | -0.203 ± 0.019 | 0.299 |
| Words shuffled | 0.080 ± 0.019 | -0.237 ± 0.021 | 0.198 |
| Punctuation only | 0.075 ± 0.015 | -0.242 ± 0.020 | 0.207 |

Qwen falls almost to a guess when punctuation is removed or the words are shuffled, while Level 0 barely changes. This does **not** show that Qwen identifies models by punctuation: the classifier reads the last token, which is normally the mark that ends the passage, and both changes put a different token there; and text without punctuation or in random order is unlike anything the model was trained on. It shows that the fine-tuned Qwen is brittle to changes the n-gram model ignores. Retraining Qwen on changed text would separate the explanations; I did not run that.

**Limits.** One model family for the clean comparison (character n-grams with a linear classifier), one split with 25 validation and 25 test prompts; text is lowercased in every variant, so capitalisation is not tested; removing punctuation also breaks contractions and hyphenated words.

## How to reproduce

**Data.** The data is not in this repository. Either download `train.csv` by hand from the [competition page](https://www.kaggle.com/competitions/name-that-llm/data) (sign in and accept the rules; no API token needed) and put it at `data/train.csv`, or use a Kaggle API token:

```
pip install kaggle
kaggle competitions download -c name-that-llm -p data
unzip data/name-that-llm.zip -d data
```

**Scripts, in the order to run them.** Level 0 and the Level 0 part of Level 3 run on a CPU in a few minutes and are deterministic. Levels 1 and 2 need a GPU (a free Colab T4 is enough; each run is under 30 minutes) and are not bit-exact on a GPU, so their numbers can differ in the third decimal.

```
pip install numpy pandas scikit-learn torch matplotlib transformers peft   # on Colab also: pip uninstall -y torchao
python data_check.py                                                        # split and class counts

python level0_name_that_llm.py                                              # Level 0
python level1_name_that_llm.py --model mlp --seeds 0 1 2 --eval-test        # Level 1
python level1_name_that_llm.py --model bilstm --seeds 0 1 2 --eval-test
python level2_qwen_name_that_llm.py --seeds 0 1 2 --tag final --eval-test   # Level 2
python level2_name_that_llm.py --seeds 0 1 2 --tag final --eval-test
python level3_name_that_llm.py                                              # Level 3
python level3_punct_stats.py
python level3_qwen_name_that_llm.py                                         # Level 3, Qwen at test time (GPU, validation only)

# validation-only side experiments quoted in the report (no test set)
python level1_name_that_llm.py --model mlp --seeds 0 --hidden 512 --tag h512
python level1_name_that_llm.py --model mlp --seeds 0 --lr 3e-4 --tag lr3e-4
python level1_name_that_llm.py --model bilstm --seeds 0 --epochs 60 --tag e60
python level2_qwen_name_that_llm.py --seeds 0
python level2_name_that_llm.py --seeds 0

# tables, figures and the report, all read from results/
python summarize_results.py level1_mlp level1_bilstm level2_Qwen3-0.6B-Base_final level2_distilroberta-base_final
python plot_curves.py level1_mlp 0
python report/make_numbers.py
python report/make_figures.py
cd report && pdflatex report && pdflatex report && cp report.pdf ..
```

On Colab, `run_on_colab.ipynb` runs Levels 0 and 1.

## Data source

Name That LLM, Kaggle: https://www.kaggle.com/competitions/name-that-llm (CC BY-SA 4.0). Not included in this repository.
