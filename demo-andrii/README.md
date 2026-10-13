# PromptWork Meter

Measures, in bits, **how much information a user gives an LLM** and whether each message **repaired** or **corrupted** the model's answer.

An open LLM (default `Qwen2.5-0.5B-Instruct`) acts as a frozen observer: after every message we ask how likely each candidate answer is, and measure how the user's message changes that. Nothing is trained.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python demo.py --hf      # real observer (~1 GB download); without --hf: toy keyword observer
```

Results go to `results/` as a CSV and a plot per conversation.

## Key metrics

| Metric | Meaning |
|---|---|
| `UIG_bits` | Bits the user moved the model toward the correct answer. +1 = its probability doubled. |
| `KL_shift_bits` | How much the user moved the model's beliefs, in any direction. |
| `IGT_user` / `IGT_model` | Chain rule: the user's vs the model's share of the uncertainty reduction. |
| `TWR` | Share of the user's words that are repeats or filler. |
| `label` | `REPAIR`, `CORRUPTION`, `RESTATEMENT`, `INFORMATIVE`, `MISLEADING`, `FILLER`, … (`TASK` = the first question, not scored). |

Methods come from *Quantifying Information Gain and Redundancy* (IGT, chain rule, TWR) and *EVINCE* (belief shift, repair vs corruption).

## Data

Four hand-written test conversations in `data/scenarios.json`: a correction, sycophancy, repetition and a step-by-step puzzle. They are controlled cases with known answers, not real user data. `--wildchat N` loads real WildChat conversations (needs `pip install datasets`), but this hasn't been run yet.

## First results (Qwen2.5-0.5B)

- Accountant corrects a tax rate: **REPAIR, +8.2 bits**
- User talks the model out of 100 °C: **CORRUPTION, −5.4 bits** (largest belief shift, KL = 12.3)
- User repeats a forgotten deadline: **RESTATEMENT**, TWR = 0.90

## Limitations

- Bits depend on the observer model, and 0.5B is noisy.
- Each conversation needs candidate answers and a known correct one.
- Thresholds are untuned.
