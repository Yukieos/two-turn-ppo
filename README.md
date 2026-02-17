# Two-turn PPO (self-correction) repo

This repository contains an example implementation of a two-turn self-correction training setup using PPO-style updates.

Key ideas described in this repo:

- "Two-turn self-correction"
- "PPO-style advantage assignment"
- "KL constraint to base/reference policy"
- "Shaped reward: r2 + α(r2-r1)"
- "Evaluation metrics: Acc@t1, Acc@t2, delta_i2c, delta_c2i"

See `src/` for the split source files.

Introduction
------------
This project demonstrates a two-turn self-correction recipe for training large language models with reinforcement learning. The model first generates an initial solution (turn 1), then generates a correction conditioned on its first attempt (turn 2). Training uses PPO-style updates, KL constraints to a base/reference policy, and a shaped reward that encourages improvements in the second turn.

Files and purpose
-----------------
- `README.md` — this overview and quick reference.
- `requirements.txt` — minimal Python dependencies to run examples (torch, numpy, tqdm).
- `notebooks/demo.ipynb` — small starter notebook showing how to import the code and run a dry example (placeholder).

Source code (in `src/`):
- `src/data.py` — dataset helpers and stubs. Load or adapt to your dataset format; includes simple preprocessing and train/test split helpers.
- `src/prompts.py` — prompt templates and helpers: `make_first_prompt(problem)` and `make_second_prompt(problem, first_solution)`.
- `src/utils.py` — text/answer utilities: normalization, boxed answer extraction, `_strip` helpers, `is_equiv`, and `compute_kl` used by training code.
- `src/ppo_datum.py` — constructs PPO datums for prompt+generation segments (packages model inputs, logprobs and advantages into the format expected by the training client).
- `src/train_stage1.py` — stage‑1 logic and training loop. Generates y1 and y2, computes r1/r2 and KL to base model, and runs PPO updates to prioritize r2 while constraining turn‑1 via KL.
- `src/train_stage2.py` — stage‑2 logic and training loop. Builds datums for reward maximization and KL penalties for both turns and uses shaped reward for turn‑2: shaped_r2 = r2 + α * (r2 − r1).
- `src/eval.py` — evaluation utilities: `evaluate_metrics(...)` computes Acc@t1, Acc@t2, delta_net, delta_i2c (incorrect→correct), and delta_c2i (correct→incorrect). Also contains a `main(...)` orchestration that wires training and evaluation (placeholder API key).

Key concepts implemented
----------------------
- Two-turn self-correction: generate then self-correct.
- PPO-style advantages: advantages assigned to generated tokens; prompt tokens get zero.
- KL constraint: KL(π_current || π_ref) is used as a penalty to keep the learned policy close to a base/reference policy.
- Shaped reward: second-turn reward is reshaped as r2 + α (r2 − r1) to reward improvement over the first turn.
- Metrics: Acc@t1, Acc@t2, delta_net (a2 − a1), delta_i2c, delta_c2i.

Quick run notes
---------------
1. Create and activate a Python environment, then install deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# If you use the Tinker SDK, install it as well (package name depends on your provider).
```

2. Provide your Tinker (or other) client and API credentials, and replace the placeholder API key in `src/eval.py` (or pass credentials via environment variables to your runner).

3. Provide a dataset (list of dicts or adapt `src/data.py` to read JSONL/CSV/HuggingFace datasets). Preprocess with `src.data.preprocess_dataset(...)` if you want normalized `gold` fields.

4. For offline testing, consider mocking the sampler/tokenizer interfaces so you can run training/evaluation without the SDK.
