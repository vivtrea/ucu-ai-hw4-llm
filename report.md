---
title: Homework 4 -- Ukrainian School Math with a Small LLM
author: Andrii Hovorov
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Task and summary
Grade-5 Ukrainian math word problems, 29 skills. Metric: exact-match accuracy on a canonical answer (integer / decimal with dot / reduced fraction).

**Final**: Gemma-3-4B-it + LoRA SFT on verified Qwen3-8B program-of-thought (PoT) solutions; the model writes Python, I execute it and read `answer`. Plus targeted self-consistency.
- **Leaderboard: 0.99438 public / 0.99598 private.** Baselines: Gemma 0.847 / 0.863, MamayLM 0.774 / 0.787.
- Model: https://huggingface.co/vivtrea/gemma-3-4b-it-uk-math-pot

## 2. Validation (notebook 00)
- Fixed split of train.csv: 25% val, stratified by skill, seed 42, 1144 train / 382 val. All comparisons below are on these 382 rows. Test rows were never used for tuning.
- One shared module (`hw4_utils.py`): prompts, answer extraction, sandboxed code execution, canonical formatting, voting.

## 3. Baseline and prompting (01–03)

Greedy decoding, same val split, both models.

| Strategy | Gemma | MamayLM |
|---|---|---|
| zero-shot | 0.678 | 0.704 |
| CoT (01 baseline prompt) | 0.898 | 0.814 |
| CoT | **0.901** | 0.806 |
| few-shot CoT (from train split) | 0.885 | 0.798 |
| PoT (writes code, executed) | 0.702 | 0.432 |
| PoT + self-consistency (5 samples) | 0.872 | 0.772 |

- Gemma is better than MamayLM on every strategy except zero-shot (opposite of the reference table on test).
- Weakest skills, Gemma CoT: N-DIVREM 0.36, N-ROUND 0.60, D-SUB 0.73, P-PCT 0.80, N-LCM 0.82. PoT is weakest on N-ROUND 0.07, F-REDUCE 0.36, N-DIVREM 0.36.
- Error analysis (03), errors per run grouped. Answer listed in `typical_errors` / code error / no answer / truncated / other.
---
1. Gemma CoT (38 errors): 7 typical (known misconceptions), 2 truncated, 29 other.
2. MamayLM PoT: 132 of 217 errors are "no answer", so it rarely writes a code block. In total 45 code errors.
3. Gemma PoT: 54 code errors, mostly fixed by sampling 5 and voting (raised 0.702 to 0.872).
---
*There was initially a bug*, `Fraction(9.2)` gave a huge denominator, so correct answers were scored wrong. Fixed in the shared executor, 02 rescored on CPU from the saved generations.

![Per-skill accuracy](images/skill_heatmap.png)

## 4. Fine-tuning (04, 05a, 06a)

**Data (04).** Teacher Qwen3-8B (vLLM, fp16), PoT prompt identical to the student model, 4 samples per train-split problem at T=0.7. A solution is kept only if executing it gives the reference answer, and at most 2 distinct per problem.
- Teacher pass@1 0.894, 2158 solutions for 1116 of 1144 problems.

**Training (05a).** Unsloth, 4-bit base, LoRA r=16, $\alpha$=16 on attention + MLP of the language model, 2 epochs, LR 2e-4, batch 4 x accum 2, loss on the model turn only. T4 has no bf16, Unsloth trains Gemma 3 in float32. 73 min, final loss is 0.25.

**Inference (06).** PoT, greedy, 4-bit, one process per GPU (vLLM does not run Gemma 3 on T4).

| Model | Val | Public / private |
|---|---|---|
| Best prompting (Gemma CoT) | 0.901 | 0.847 / 0.863 (01 CoT) |
| **SFT (05a), PoT** | **0.9948** (380/382) | **0.988 / 0.988** |

**Remaining errors.** the model converts decimals by hand in comments and hard-codes a wrong value, e.g. `Fraction(9, 10)  # 9,8 = 98/10`.

## 5. Inference improvements on the SFT model (06a_targeted_sc*)
Only "suspicious" rows are re-sampled (N=5, T=0.7). Rows are chosen from model outputs only; every answer still comes from executed model code.

---
"suspicious" if the two fine-tuned models disagree (sft and sft+synthetic data) or code doesnt use problem's numbers as written (e.g. some missing from code body)
---

| Step | Rows re-sampled (val / test) | Vote | Val | Public / private | Test answers changed |
|---|---|---|---|---|---|
| SFT alone | – | – | 0.9948 | 0.988 / 0.988 | – |
| + rows where SFT and SFT+synthetic disagree | 5 / 110 | [a, b, 5 samples], ties -> a | 0.9974 | 0.993 / 0.995 | 27 |
| + rows whose code does not use the statement's numbers literally | 108 / 908 | [current, 5 samples] | 1.0000 | **0.994 / 0.996** | 6 |

## 6. Bonus: distillation and synthetic data (04, 05b, 06b)
- Distillation from Qwen3-8B into Gemma (section 4).
- Synthetic problems: the teacher wrote 1 new problem per train-split problem (same skill and type) resulting in 1144, 1028 after filters (exact copies of train/test removed), 988 kept where $\geq$ 3 of 4 executed teacher solutions agree. 1976 extra examples.
- 05b: same setup on real + synthetic (4134 examples, 2 h 17 min).

| Data | Val | Public / private |
|---|---|---|
| real only (05a) | **0.9948** | **0.988 / 0.988** |
| real + synthetic (05b) | 0.9869 | 0.971 / 0.974 |

- Synthetic data hurt (−0.8 val, −1.7 public, −1.4 private). New errors are scale slips (138 becomes 13800, 2.962 becomes 296.2). Possible reason: synthetic answers are only agreed by teacher model, but that doesnt mean they are correct.

## 7. What did not work
- **Literal-number teacher data (04c to 05c).** Teacher told to write numbers exactly as in the statement; kept only if correct and literal. 2009 solutions / 1032 problems. Val 0.9817 (375/382), test not run. 5 of 7 errors are unit or percent scale.
- **Synthetic problems** (section 6).
- **Capping generation at 512 tokens** to save time, 6 correct answers were lost.
- **MamayLM with PoT**: mostly no code block, not fine-tuned (Gemma was better in every prompted setting).

## 8. Conclusions
1. Program-of-thought only works after fine-tuning: 0.70 prompted to 0.995 after SFT on 2158 verified teacher programs.
2. Extra unverified synthetic data hurt.
3. Cheap targeted self-consistency on "suspicious" rows only, with two rounds, private rose 0.988 -> 0.995 -> 0.996.

## 9. Final model and how to run
**Selected submissions:** `submission_gemma_sft_real_pot_tsc_lit.csv` (0.99438 / 0.99598) and `submission_gemma_sft_real_pot_tsc.csv` (0.99344 / 0.99478).

**Environment.** Kaggle, Python 3.13, GPU T4 x2, `unsloth==2026.12.4` (transformers 5.17, torch 2.11); vLLM only for the teacher.

| Step | Notebook | Hardware | Produces |
|---|---|---|---|
| 1 | `00_setup` | CPU | `hw4_utils.py`, `split.csv` |
| 2 | `04_teacher_data` | T4 x2 (vLLM) | `sft_data.jsonl` |
| 3 | `05a_sft_gemma_teacher_real` | T4 | `adapter_gemma_pot_real`, merged model |
| 4 | `06a_inference_sft_real_val` / `_test` | T4 x2 | val score, `submission_gemma_sft_real_pot.csv` |
| 5 | `05b` + `06b_*` | T4 | second model for the disagreement set |
| 6 | `06a_targeted_sc` | T4 x2 | `submission_gemma_sft_real_pot_tsc.csv` |
| 7 | `06a_targeted_sc_literal_val` / `_test` | T4 x2 | **`submission_gemma_sft_real_pot_tsc_lit.csv`** |
| 8 | `07_publish` | CPU | Hugging Face adapter + model card |

`notebooks/README.md` lists all notebooks.

**Remark:** The tables with results of evaluation in this report were asked to be generated by generative ai based on summary tables from notebooks and then were slightly edited. the orders to run table was also generated. aside from that thats all folks.

