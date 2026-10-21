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

## Combined pipeline (with Mariia's semantic gain)

`combined.py` runs both methods on the same conversations:

1. **Load**: the test scenarios, or a WildChat JSONL from `../examples/prepare_wildchat.py`.
2. **Screen**: Mariia's Gaussian semantic gain (`../promptwork`) on every user turn: *how much is new*.
3. **Judge**: the LLM observer's UIG on the top-screened conversations: *does it move toward the answer*.
4. **Combine**: one label per user turn from both axes, plus a quadrant plot.

```bash
python combined.py                      # toy embedder + toy observer, instant
pip install "sentence-transformers<5"   # for the real embedder
python combined.py --real
python combined.py --real --jsonl ../data/<file>.jsonl --language English --limit 200 --screen-top 20
```

| | UIG ≥ 0.5 bits | UIG ≤ −0.5 bits | small UIG |
|---|---|---|---|
| **much new content** | INFORMATIVE | MISLEADING | NEW_BUT_NO_EFFECT |
| **little new content** | RESTATEMENT | MISLEADING | REPETITION / FILLER |

REPAIR and CORRUPTION (the top answer flips) take priority. Output goes to `results_combined/combined_turns.csv` and `quadrants.png`.
The default embedder is multilingual MiniLM, because Mariia's Qwen3-Embedding needs `transformers>=4.51`, which Intel Macs can't use; pass `--embed-model Qwen/Qwen3-Embedding-0.6B` elsewhere.

## Limitations

- Bits depend on the observer model, and 0.5B is noisy.
- Each conversation needs candidate answers and a known correct one.
- Thresholds are untuned.
