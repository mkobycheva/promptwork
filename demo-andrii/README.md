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

Four hand-written scenarios (correction, sycophancy, repetition and a puzzle)
and three Ukrainian toy dialogues live in
`promptwork/loaders/fixtures/scenarios.json`. They are synthetic, not real user
data. The demo runs the four scenarios; `--jsonl PATH --limit N` reads prepared
local conversations through the shared reader, with no dataset download.
The old unpinned `--wildchat` streaming option has been removed.

## First results (Qwen2.5-0.5B)

- Accountant corrects a tax rate: **REPAIR, +8.2 bits**
- User talks the model out of 100 °C: **CORRUPTION, −5.4 bits** (largest belief shift, KL = 12.3)
- User repeats a forgotten deadline: **RESTATEMENT**, TWR = 0.90

## Combined pilot (semantic gain + UIG)

The unified pilot uses the existing pinned WildChat JSONL, samples from the full
eligible language pool with a fixed seed, computes sem_bits for all sampled user
turns, and judges all/random/top conversations. Full hashes, model revisions,
IG settings, thresholds, scores and provenance are stored in a new run directory.

See [the pilot guide](../docs/COMBINED_PILOT.md) for local instructions and
[the fixed config](../configs/combined_pilot.json). HFObserver in `pwmeter/` now owns portable negative-count cache restoration.
Orchestration and target lookup remain in `combined_support.py`; the duplicate
observer wrapper and its raw-score/truncation statistics have been removed.

```sh
# From the repository root:
python demo-andrii/combined.py                         # all toy scenarios
python demo-andrii/combined.py --config configs/combined_pilot.json  # toy pilot check
python examples/prepare_combined_models.py --config configs/combined_pilot.json  # online once
python demo-andrii/combined.py --config configs/combined_pilot.json --real       # cached models only
```

Both formats use explicit `--length-norm mean` by default; `--select random` and
`--seed 0` remain CLI defaults, while the pilot config sets `all` and seed 42.
Scenario mode judges every scenario. JSONL runs require one explicit language;
`--limit` is now the random sample size after scanning all eligible rows.
`top` ranks summed sem_bits excluding the first user turn; no keyword cues.
`random` selects `--screen-top` from the already fixed sample.

`sem_bits` is total user-turn IG in bits, not per chunk. Novel means
`sem_bits >= sem_low` and `TWR < 0.5`. Without `--sem-low`, the selected sample's
non-first-user median is a temporary threshold recorded before judging; quantiles
10/25/50/75/90 are printed. TASK and outcome-based REPAIR/CORRUPTION take priority;
other logic and ±0.5 UIG thresholds remain unchanged. Spearman is a rank
correlation, not proof that axes are complementary.

CSV columns: conversation, language, turn, user_text, sem_bits, UIG_bits, TWR,
outcome, label, combined_label. Original and combined labels remain separate.
`screened_turns.csv` includes every sampled user turn and its judged flag.
A plot, selected hashes/JSONL, review distributions/scores, log and manifest
accompany it under `results/combined/<UTC timestamp>/`.

`mean` induces length-normalized candidate probabilities, not full-answer
likelihood. WildChat's actual final assistant answer is the reference proxy,
not independently verified truth. The wrapper correctly maps repeated final
answers back to their candidate indices. Both models are pinned Qwen snapshots;
real scoring performs no downloads. The model helper performs only the explicit
one-time model download, not a dataset download.

## Limitations

- Bits depend on the observer model, and 0.5B is noisy.
- Each conversation needs candidate answers and a known correct one.
- Thresholds are untuned.

Offline verification: 7 tests in `demo-andrii/tests`, plus 86 root tests. The
negative-only cache API test now exercises HFObserver directly. The obsolete
Colab notebook/exporter are removed. The two candidate builders are retained:
standalone targets the last distinct reply, while combined targets the actual
last reply (these differ on A/B/A). Optional ordinal metrics and extra standalone
CSV diagnostics remain part of the API/output contract. Real regression commands
are in the [pilot guide](../docs/COMBINED_PILOT.md#cleanup-regression-check).
