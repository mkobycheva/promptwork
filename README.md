# PROMPTWORK

PROMPTWORK is a Python research library for exploring how much new information
users and assistants contribute during a dialogue. It scores each turn using
Gaussian information gain in embedding space and includes a reproducible,
language-agnostic workflow for local WildChat experiments.

The base metric comes from He, Kasiviswanathan and Janzing, *Measuring Semantic
Progress in Multi-turn Dialogue via Information Gain* (arXiv 2606.12332).
The paper scores assistant answers; our user-turn scoring is an **experimental
extension**, inspired by its chain-rule decomposition.

**The score measures embedding novelty, not correctness or usefulness.** It does
not identify corrections versus agreements or measure what an LLM already knows.

For algorithms, parameters, data preparation, manifests, and the detailed
roadmap, see the [technical guide](docs/TECHNICAL.md).

## What is implemented

- Per-turn information gain, relevance weights, role totals, and user share.
- Three ways to accumulate evidence: both roles, users only, or assistants only.
- Configurable user relevance anchors and sentence/list segmentation.
- A lightweight toy embedder and optional neural embeddings.
- Pinned, selective WildChat downloads followed by local per-language scoring.
- Experiment CSVs, selected conversation hashes, and reproducibility manifests.

The Gaussian-only workflow has a recorded real WildChat run on 10 English
dialogues. The combined pilot supports local CPU/GPU execution;
existing real outputs need regression comparison and manual evaluation. The latest offline suites passed
**133 tests at the repository root** and **6 in `demo-andrii/`**. Semantic effectiveness has not yet been established.

## Install

Requires Python 3.10 or newer. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,data]'
```

For neural embeddings, also install the `st` extra:

```sh
python -m pip install -e '.[st,data,dev]'
```

Without activating the environment, use `.venv/bin/python` instead of `python`.

## Try it offline

Check the embedder first, then run the demos:

```sh
python examples/check_embedder.py --toy
python examples/demo.py
python examples/wildchat_run.py --toy
```

The demos compare scoring modes on fictional dialogues. The WildChat toy run
writes its artifacts into a new directory under `results/`.
**HashingEmbedder is a toy based on word overlap; its scores are not semantic
research results.** These commands require no model or dataset downloads.

## Use the library

```python
from promptwork import HashingEmbedder, IGConfig, score_dialogue

turns = [
    {"role": "user", "content": "Prepare a quarterly report. Revenue is 100000."},
    {"role": "assistant", "content": "The report needs an applicable tax rate."},
    {"role": "user", "content": "Use a tax rate of 5% for this example."},
]

result = score_dialogue(turns, HashingEmbedder(), config=IGConfig())
print(result.total)
print(result.by_role())
for turn in result.turns:
    print(turn.index, turn.role, turn.ig)
```

By default, both users and assistants update one shared state. User-only mode
instead compares each user turn with earlier user evidence. Assistant-only mode
follows the paper's choice of whose evidence updates state.
See [configuration details](docs/TECHNICAL.md#configuration) before interpreting
results or changing these settings.

## Combined pilot on your computer

Use the [combined pilot guide](docs/COMBINED_PILOT.md) for the semantic + UIG
experiment. The local runner pins both Qwen snapshots and writes a separate run
directory. The Colab notebook and upload-bundle exporter have been retired.
Models are prepared separately; scoring resolves cached snapshots only.

## Run a WildChat experiment

The workflow has two stages: prepare a local JSONL from pinned dataset shards,
then select and score conversations independently per language. No language
receives special treatment, and summaries do not pool languages.

Once data and the embedding model are cached, scoring runs offline. Follow the
[step-by-step WildChat instructions](docs/TECHNICAL.md#reproducing-the-wildchat-run)
for download confirmation, authentication, language selection, and commands.
Keep public-dataset text local; `--no-text` omits text prefixes from result CSVs.

Dialogue selection is reproducible for the same input and parameters. Numerical
scores can differ slightly across hardware and library versions. Scores for
different scripts should be read per language; the current segmentation and
chunk-length rules do not establish cross-language comparability.

## Project layout

| Directory | Purpose |
| --- | --- |
| `promptwork/` | Library and shared `loaders/` data layer |
| `demo-andrii/` | UIG observer, standalone demo and combined runner |
| `scripts/` | Manual real-run orchestration, summaries and CSV comparison |
| `examples/` | Embedder check, demos, dataset preparation, scoring, and inspection |
| `tests/` | Offline tests |
| `docs/` | Technical reference and detailed roadmap |
| `data/`, `results/` | Local artifacts excluded from Git |

To run the complete test suite after installing `dev` and `data`:

```sh
python -m pytest -q --tb=short
(cd demo-andrii && python -m pytest -q --tb=short)
```

## What remains

The next steps are real-data validation, labelled evaluation of user turn types,
comparison of state modes and embedding models, and language-aware segmentation
validation. Engineering work includes stronger model/dependency pinning. Dialogue selection
now keeps only IDs, languages and message counts before loading selected texts.

Correction detection and novelty relative to the LLM are not implemented.
The [detailed roadmap](docs/TECHNICAL.md#work-left) separates empirical,
research, and engineering tasks.

## Shared data layer

`promptwork.loaders` provides one validated JSONL reader for pinned WildChat-1M,
WildFeedback's `sat_dsat_annotation`, and seven packaged synthetic fixtures.
Existing WildChat JSONL files and checksums remain valid. Labels are metadata;
they never affect selection or scoring.

```sh
python -m promptwork.loaders prepare wildchat --languages English --yes
python -m promptwork.loaders prepare wildfeedback --yes
python examples/wildchat_run.py --input data/wildchat/wildchat_english_7d6490e4_s0-7_f0.05.jsonl --languages English --n-per-language 100 --no-text
python examples/wildchat_run.py --input data/wildfeedback/wildfeedback_English_33d02fbd_f0.05.jsonl --languages English --n-per-language 100 --no-text
```

Cache the embedding model first; scoring is offline. The in-memory schema is
`{id, source, language, turns: [{role, content, labels?}], meta?}`; disk records
retain `conversation_hash` instead of `id`. Selection uses two passes and the
existing seeded sample over sorted hashes. See the [technical guide](docs/TECHNICAL.md#shared-data-layer)
for commits, reconstruction rules, manifests, and combined-run instructions.

## Compare a cleanup run

Real scoring is manual. To rerun just the existing WildChat combined experiment
into a new directory, see the exact command in the [pilot guide](docs/COMBINED_PILOT.md#cleanup-regression-check).
Its CSV can then be compared with `scripts/compare_combined_runs.py` (no models).
The observer implementation is HFObserver; its duplicate wrapper was removed.
Raw observer score-history and observer-truncation JSON fields are no longer
exported. Probability states and all CSV columns remain available.

## Hindsight axis

`promptwork.hindsight` measures how a user's follow-up changes one measuring
model's likelihood of a specific logged previous assistant answer:
`A_j = log p(y_j | x, o) - log p(y_j | x)`. Values are **nats**; named `_bits`
aggregates divide by ln(2). `log_ratio_sum` is a logged-response log-ratio, not a KL.
It measures follow-up informativeness for that answer/model, not factual novelty,
correctness or value to a provider. Logs from other, often stronger, models make
this an **off-policy** measurement.

The axis uses a fixed hindsight template and cached local models only; it does
not train, sample or generate. Results depend on wording and model capability.
Small models may use follow-ups poorly; the unrelated-follow-up null control
helps assess specificity. With a small model, specificity near zero or negative
is a possible outcome and is reported as is. Null columns include mean_A_null,
mean_abs_A_null and frac_abs_gt_tau_null. SUMMARY.md reports paired differences,
separate truncation shares/non-truncated specificity, conversation-cluster 95%
intervals (2000 repetitions, seed 42; unreliable below 30 conversations), and
NumPy Spearman correlations with token count/base NLL. Preflight outcome and max
batch difference are saved even on failure; a failed smoke preflight stops the
runner. `msg_index` matches Gaussian message indices;
`user_turn_no` matches observer-UIG numbering.

Prepared manual commands (not run during implementation):

```sh
SMOKE=1 PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_sdpo.sh
N=100 PYTHON=.venv/bin/python DEVICE=mps bash scripts/run_sdpo.sh
```

Use separate new run directories for smoke/full runs, or pass the same directory
to resume a matching completed run. Set `DEVICE=cpu` if needed; leaving DEVICE
unset lets the backend choose MPS when available, otherwise CPU. See the
[technical details](docs/TECHNICAL.md#hindsight-axis) for limits and interpretation.

## Combined three-axis run

`python -m promptwork.loaders prepare wildfeedback-curated` prepares context-only
histories from the paper's `wildfeedback` subset (pinned converted parquet;
chosen/rejected are never read). The existing `wildfeedback` source instead
hash-samples annotated WildChat conversations; it is not that curated subset.
`combined.py --hindsight --no-text` shares one observer model/tokenizer for UIG
and hindsight, scoring hindsight only on judged conversations. The first user
turn has no hindsight value. Six numeric `hs_` columns and `three_axes.png` are
added; ordinary `quadrants.png` and default CSV/review/selected artifacts remain
unchanged. Stdout additionally reports aggregate loaded/eligible counts.
Numbers from different measuring models or dtypes are not directly comparable.
Use [colab/combined.ipynb](colab/combined.ipynb) for a manual Qwen3-4B GPU run;
see [the technical details](docs/TECHNICAL.md#combined-three-axis-run).

## Hindsight positive control

`python -m promptwork.hindsight.controls --model <local-snapshot> --device cuda
--dtype float16 --run-dir <new-directory>` scores twelve invented English errors
against explicit corrections, same-topic follow-ups, unrelated text and thanks.
Character offsets locate error tokens; localization is mean signed advantage on
error tokens minus that on other response tokens (EOS excluded from both groups).
The pre-set project criterion, not a literature criterion, is correction
localization lower than both unrelated and same-topic controls in at least 10/12
cases for each comparison. CSV values are nats; the summary also gives bits.
Combined supports `--embed-batch-size 1` for smaller GPUs (default remains 32),
recorded in the model metadata; no notebook source patch is needed.

The controls run adds an `empty` follow-up without editing the invented cases,
to measure the effect of the fixed hindsight block alone.
Pass `--dump-tokens` to write synthetic-only `controls_tokens.csv` (including
separately flagged EOS rows), then run `python scripts/analyze_controls.py --input
<run-dir>/controls_tokens.csv` for position buckets, prefix-drop/raw/NET localization,
paired sign counts, length correlations and error-token diagnostics.
The resulting `controls_exploratory.md` is EXPLORATORY and separate from the
PRE-REGISTERED four-follow-up summary and its unchanged 10/12 criterion.
