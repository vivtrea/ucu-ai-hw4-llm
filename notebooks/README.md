# Notebooks

Run in number order. Every notebook ran on Kaggle (GPU notebooks on T4 x2 or x1); outputs are in `../outputs/<notebook>/`.
`hw4_utils.py`, `run_hf.py` and `run_vllm.py` are written by `00_setup`, and every other notebook imports them from its output.

`05_sft` and `06_inference` are templates: each experiment is a copy with different settings, saved under its own name.
Letters mark the experiment line:

- **a**: SFT on verified teacher solutions for real train problems
- **b**: a + synthetic problems
- **c**: a with teacher solutions in literal-number style

| Notebook | Task part | Hardware | What it does | Main output |
|---|---|---|---|---|
| `00_setup` | – | CPU | Shared helpers, fixed val split (25%, stratified by skill, seed 42), self-tests | `hw4_utils.py`, `split.csv` |
| `01_baseline` | Inference | GPU | Both base models with a CoT prompt, val and test | `submission_gemma.csv` (public 0.847) |
| `02_prompting` | Prompting | GPU | 2 models × 5 strategies (zero-shot, CoT, few-shot CoT, PoT, PoT self-consistency) on val; scoring re-run on CPU after a fix | `results.csv`, `per_skill.csv` |
| `03_error_analysis` | Prompting | CPU | Per-skill heatmap, accuracy by answer type, error categories with `typical_errors` | `skill_heatmap.png`, `val_errors.csv` |
| `04_teacher_data` | Fine-tuning, bonus | GPU (vLLM) | Qwen3-8B PoT solutions for train problems, checked against the answer; synthetic problems with majority-verified answers | `sft_data.jsonl` |
| `04c_teacher_data_literal` | Fine-tuning | GPU (vLLM) | Teacher solutions with numbers written literally, no hand arithmetic | `sft_data_c.jsonl` |
| `05_sft` | Fine-tuning | GPU | Template: LoRA SFT with Unsloth, 4-bit | – |
| `05a_sft_gemma_teacher_real` | Fine-tuning | GPU | 05 on real problems | `merged_gemma_pot_real` |
| `05b_sft_gemma_teacher_real_syn` | Bonus | GPU | 05 on real + synthetic problems | `merged_gemma_pot_real_syn` |
| `05c_sft_gemma_teacher_literal` | Fine-tuning | GPU | 05 on the literal-style data from 04c | `merged_gemma_pot_literal` |
| `06_inference` | All | GPU | Template: val score and test submission for any model × strategy | – |
| `06a_inference_sft_real_val` / `_test` | Fine-tuning | GPU | 05a model, PoT | val 0.9948, public 0.988 |
| `06b_inference_sft_real_syn_val` / `_test` | Bonus | GPU | 05b model, PoT | val 0.9869, public 0.971 |
| `06c_inference_sft_literal_val` | Fine-tuning | GPU | 05c model, PoT (val only: below 06a, test not run) | val 0.9817 |
| `06a_targeted_sc` | Inference | GPU | Self-consistency only on rows where 06a and 06b disagree | val 0.9974, public 0.99344 |
| `06a_targeted_sc_literal_val` / `_test` | Inference | GPU | Second round: self-consistency on rows whose 06a code does not use the statement's numbers as written (6 test answers changed) | val 1.0000 |
| `07_publish` | Fine-tuning | CPU | Model card and upload to Hugging Face | – |
