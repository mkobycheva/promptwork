# PROMPTWORK technical guide

[Back to the project overview](../README.md).

This guide documents the implemented metric, configuration, segmentation,
embedding adapters, reproducible WildChat workflow, validation, and remaining
research and engineering work. All commands run from the repository root.

## Guide contents

- [Metric calculations](#what-the-metric-computes)
- [Configuration and scoring modes](#configuration)
- [Segmentation](#segmentation-specifics)
- [Embedding adapters](#embedders)
- [Reproducing the WildChat run](#reproducing-the-wildchat-run)
- [Output artifacts](#output-artifacts-and-how-to-read-them)
- [Reproducibility boundaries](#reproducibility-boundaries)
- [Tests](#tests)
- [Repository map](#repository-map)
- [Interpretation limits](#interpretation-limits)
- [Work left](#work-left)

PROMPTWORK is a small Python research library for measuring how much new
embedding-space information each user or assistant turn adds to a dialogue.
It also includes a reproducible workflow for preparing and scoring local
WildChat conversations across languages.

The base metric is Gaussian information gain from He, Kasiviswanathan and
Janzing, *Measuring Semantic Progress in Multi-turn Dialogue via Information
Gain* (arXiv 2606.12332). The implementation was developed after reading
Section 4, Algorithm 1, and Appendix H/Table 4 of the supplied PDF.

The paper scores assistant answers. PROMPTWORK extends the same Gaussian
mechanism to user turns and offers different ways to condition their scores.
**Those user-turn extensions are experimental.** They are inspired by the
user contribution term in the paper's Eq. 2; they are not a validated estimator
of that mutual-information term.

## Current status

Implemented:

- A NumPy Gaussian posterior with fast Woodbury updates and a slow test reference.
- Per-turn scores, final relevance weights, role totals, and user share.
- Three state modes and three experimental user relevance modes.
- Sentence/list segmentation, including lowercase starts and wrapped prose.
- A deterministic toy embedder and an optional SentenceTransformers adapter.
- A fictional accounting demo comparing modes.
- Pinned, shard-selective WildChat preparation with checksums and manifests.
- Local, deterministic per-language selection and seven-config scoring.
- Offline tests using random vectors, synthetic dialogues, and synthetic parquet.

The latest offline suites passed **133 tests at the repository root** and
**6 in `demo-andrii/`**. Both WildChat scripts compiled,
and the offline toy runner completed. Local artifacts confirm preparation of shard 0 and a real Gaussian-only
run on ten English dialogues. The pretrained combined pilot has not been run
as part of these checks; see [the pilot guide](COMBINED_PILOT.md). We have an
implementation and an offline verification suite, not empirical evidence that
the metric identifies useful user contributions.

## Install

Requires Python 3.10 or newer. Run commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,data]'
```

This installs the library, test tools, and parquet/Hub preparation tools.
For neural embeddings, add the `st` extra:

```sh
python -m pip install -e '.[st,data,dev]'
```

| Dependency group | Purpose |
| --- | --- |
| Required: `numpy` | Core metric and vector operations |
| `st`: `sentence-transformers` | Neural embedding adapter |
| `data`: `huggingface_hub`, `pyarrow` | Dataset preparation |
| `dev`: `pytest` | Tests |

The current pipeline does not require `datasets`. Importing `promptwork` does
not import Torch or SentenceTransformers; neural dependencies are loaded when
the neural adapter is constructed.

If you do not activate the environment, replace `python` with
`.venv/bin/python` in the commands below.

## Start with an offline demo

Check the embedder before running a demo or experiment:

```sh
python examples/check_embedder.py --toy
python examples/demo.py
python examples/wildchat_run.py --toy
```

The first demo prints per-turn chunk counts, mean weights, gains, and cumulative
gains for all three user relevance modes. It also compares user gains under
`both` and `user_only`.

The WildChat toy runner uses three synthetic accounting conversations: a
correction, filler, and repeated information. It writes the same artifact format
as a real run, under a new directory in `results/`.

All toy runs use `HashingEmbedder`. Its vectors represent word-count overlap,
not semantic meaning. **Toy scores are for checking mechanics, not research
conclusions.** Accounting statements in these examples are fictional and include
intentional errors.

## Library quickstart

```python
from promptwork import HashingEmbedder, IGConfig, score_dialogue

turns = [
    {"role": "user", "content": "Prepare a quarterly report. Revenue is 100000."},
    {"role": "assistant", "content": "The report needs revenue and the applicable tax rate."},
    {"role": "user", "content": "Use a tax rate of 5% for this example."},
]

result = score_dialogue(turns, HashingEmbedder(), config=IGConfig())

print(result.total)       # Total Gaussian gain, in nats
print(result.by_role())   # {"user": ..., "assistant": ...}
print(result.user_share)  # User gain / total gain; 0 when total is 0

for turn in result.turns:
    print(turn.index, turn.role, turn.weights, turn.ig, turn.cumulative_ig)
```

`TurnScore` exposes:

| Field | Meaning |
| --- | --- |
| `index` | Position in the original input sequence |
| `role` | `user` or `assistant` |
| `n_chunks` | Number of evidence chunks retained by segmentation |
| `n_active_chunks` | Number of positive-weight chunks enabled to update state |
| `weights` | Final per-chunk relevance weights after exponent and cutoff |
| `ig` | This turn's gain in nats |
| `cumulative_ig` | Sum of gains through this turn |

Roles such as `system` are ignored, including for anchor selection, and produce
no result row. Empty user/assistant turns still produce rows with zero chunks
and zero gain. Each scoring call starts a fresh posterior for that dialogue.

## What the metric computes

A dialogue starts with isotropic uncertainty:

```text
Sigma_0 = sigma0_sq * I
J_0 = inverse(Sigma_0)
```

For each enabled turn, the implementation splits evidence into chunks, embeds
them, and assigns relevance weights. For an anchor vector `q` and chunk `z_i`:

```text
w_i = max(0, cosine(q, z_i)) ** beta
w_i = 0 when w_i < eta
alpha_i = w_i / sigma_sq
J_new = J_old + sum(alpha_i * z_i * z_i.T)
IG = 0.5 * (logdet(J_new) - logdet(J_old))
```

Without an anchor, weights are exactly 1 and bypass the cutoff. A zero-vector
anchor has cosine zero. SentenceTransformerEmbedder returns L2-normalized
embeddings, and the posterior uses those normalized vectors. The core does not normalize custom embedder
outputs; it uses the vectors supplied by the adapter.

The production code stores covariance rather than precision. After dropping
zero-weight chunks, it computes:

```text
B = sqrt(A) * Z
M = I + B * Sigma * B.T
IG = 0.5 * logdet(M)
Sigma_new = Sigma - Sigma * B.T * solve(M, B * Sigma)
```

`M` is sized by active chunks, not embedding dimension. The code solves this
system without explicitly computing an inverse, checks the determinant sign,
and symmetrizes the updated covariance. A turn with no active chunks returns
exactly zero and leaves the posterior unchanged.

Storage is still O(d²), and turn cost includes O(md² + m²d + m³), where `d` is
embedding dimension and `m` is active chunks. High-dimensional embeddings and
very long answers can therefore be expensive.

The slow reference accumulates precision and computes its full log determinant.
It exists for tests and is not used by `score_dialogue`. Both posterior APIs take
already-divided `alpha`; scoring performs the division by `sigma_sq` once.
Unlike the paper's optional numerical jitter, the fast implementation raises on
an invalid determinant rather than silently adding jitter.

## Configuration

All current defaults:

| Parameter | Default | Effect |
| --- | --- | --- |
| `sigma0_sq` | `1.0` | Isotropic prior variance |
| `sigma_sq` | `0.25` | Observation variance; smaller values increase precision updates |
| `beta` | `1.0` | Exponent applied to nonnegative cosine relevance |
| `eta` | `0.05` | Weights strictly below this are zeroed |
| `min_chunk_chars` | `12` | Minimum retained chunk length |
| `keep_short_turns` | `True` | Retain a whole nonempty turn if no chunk survives |
| `state_roles` | `"both"` | Whose evidence updates the shared posterior |
| `user_relevance` | `"none"` | User-chunk relevance anchor |
| `join_wrapped_lines` | `True` | Join unfinished prose across single newlines |

The numerical defaults and minimum chunk length follow Table 4. Scoring users,
retaining short turns, and the revised segmentation are explicit extensions.

### State roles: what counts as prior evidence?

| `state_roles` | Posterior receives | Meaning of a user gain |
| --- | --- | --- |
| `both` | User and assistant evidence, in dialogue order | Novelty relative to all previously incorporated evidence |
| `user_only` | User evidence only | Novelty relative to what the user contributed earlier |
| `assistant_only` | Assistant evidence only | Zero; this follows the paper's assistant-only state updates |

In `user_only`, assistant text can still provide a relevance anchor, but it never
updates the posterior. A user agreeing with the assistant may therefore have
higher gain than under `both`, because the assistant evidence has not reduced
uncertainty in that direction.

Disabled turns retain their chunks and report weights of 1, zero gain, and zero
active chunks. Their chunks are not embedded for evidence, although the same
string may be needed as an anchor or enabled evidence elsewhere.

`user_share` is mechanically 1 in positive-total `user_only` runs, and 0 in
`assistant_only` runs. It is 0 for any zero-total run. Compare `user_ig` across
state modes rather than treating those shares as a finding.

### User relevance: what is a chunk relevant to?

All three user relevance modes are experimental:

| `user_relevance` | Anchor for an enabled user turn |
| --- | --- |
| `none` | No anchor; every chunk gets weight 1 |
| `first_user` | Full first nonempty user message; that first turn is unanchored |
| `previous_assistant` | Full most recent preceding nonempty assistant message |

Without a preceding assistant, `previous_assistant` gives weights of 1. Two
consecutive user turns use the same preceding assistant anchor. Assistant turns
always use the full most recent preceding nonempty user message, regardless of
`user_relevance`.

Anchor text is stripped before embedding. Identical strings are deduplicated,
and empty turns do not replace prior anchors. The core scorer makes one batched
embedding call per dialogue when embeddings are needed. Each chunk is encoded
independently, without dialogue context; an anchor is encoded as one full string.

### Paper-style configuration

```python
config = IGConfig(
    state_roles="assistant_only",
    keep_short_turns=False,
    join_wrapped_lines=False,
)
```

This matches assistant-only state updates and drops short evidence, while
restoring newline boundaries. It does not reproduce an original segmenter
exactly: the current abbreviation-aware sentence rules remain in effect.

The runner's config named `assistant_only|paper` sets `assistant_only` and
`keep_short_turns=False`, but leaves `join_wrapped_lines=True`. Its name denotes
paper-style state and short-turn settings, not exact replication of every
preprocessing detail.

## Segmentation specifics

The current splitter:

- Strips bullet markers and one/two-digit numbered-list markers.
- Keeps paragraphs and separate list items apart.
- Joins ordinary hard-wrapped prose when `join_wrapped_lines=True`.
- Splits ordinary periods before lowercase or uppercase letters, subject to
  abbreviation, unit, initial, and bare-number rules.
- Splits question/exclamation endings before lowercase starts as well.
- Splits ellipses and unit abbreviations only before uppercase starts or opening
  quotes/brackets.
- Supports Chinese/Japanese sentence terminators without following whitespace.

Examples that remain intact include `5.5%`, `ст. 293 ПКУ`, and `Dr. Smith`.
The abbreviation rule also works across a newline, such as `Dr.\nSmith`.
`No.` is ambiguous: the splitter treats it as an abbreviation, so a standalone
answer followed by another sentence can remain joined.

Length filtering applies after segmentation. If at least one chunk survives,
shorter chunks are dropped. The whole-turn fallback applies only when no chunk
survives. This preserves short turns such as `ставка 5%`, but it does not preserve
every short sentence inside a longer turn.

This remains a heuristic, not a grammatical parser. Unmarked lines may join an
unfinished list item. The segmenter and 12-character threshold were designed
around spaces and letter case, particularly Latin/Cyrillic text. Supporting CJK
punctuation does not make scores comparable across scripts.

## Embedders

`HashingEmbedder(dim=256)` lowercases Unicode word tokens, applies signed CRC32
feature hashing, and L2-normalizes nonzero vectors. Empty text yields a zero
vector. It is deterministic across Python hash seeds, but collisions and missing
semantic understanding make it suitable only for tests and demonstrations.

`SentenceTransformerEmbedder` defaults to `Qwen/Qwen3-Embedding-0.6B`, with
configurable model name, device, and batch size (default 32). It returns float64
arrays containing L2-normalized model embeddings. Alternative model names can
be supplied without changing scoring code; their suitability has not been established here.

Model-specific query prefixes, instructions, and document/query distinctions
are not added automatically. If a model needs them, implement an adapter with
`embed(texts: list[str]) -> numpy.ndarray` returning finite `(n, d)` vectors.

## Reproducing the WildChat run

The dataset pipeline gives no language special treatment. Language filters are
case-insensitive, selection is per language, and summaries do not pool languages.
The toy examples happen to be Ukrainian; they do not define selection defaults.

### 1. Cache and check the embedding model while online

```sh
python examples/check_embedder.py --model Qwen/Qwen3-Embedding-0.6B
python examples/demo.py --model Qwen/Qwen3-Embedding-0.6B
```

The check must run before the demo. Model files are cached separately from the
dataset. Keep that cache available for subsequent offline scoring.

### 2. Prepare a pinned local dataset once

```sh
python examples/prepare_wildchat.py \
  --revision 7d6490e462285cf85d91eabea0f9a954fbddcd1f \
  --shards 0,7 \
  --languages all \
  --sample-fraction 0.05 \
  --yes
```

The dataset defaults to `allenai/WildChat-1M`. The revision above is also the
script's default and is passed explicitly to both Hub listing and download.

Preparation first lists shard names and sizes at that revision. It validates
indices, prints the selected file count and download size, and downloads only
exact selected filenames. No wildcard can fetch unselected shards. Default
shards are 0 and 7; `--shards all` selects every shard.

Omit `--yes` to review the size and confirm interactively. Non-interactive
sessions without `--yes` stop before downloading. Hub downloads use their cache
and resumable behavior; the printed size is an upper bound, not a prediction of
uncached bytes.

If authentication is needed, set `HF_TOKEN`. WildChat-1M may not require login;
WildChat-1M-Full is gated. Depending on the installed CLI version, login is
`hf auth login` or the older `huggingface-cli login`.

Preparation processes parquet files individually. Within each row group it
reads language labels first, counts all scanned labels, and selects language
row indices before converting conversations into Python objects. Parquet can
still decode conversation columns for the whole selected row group internally.

It filters message count, then keeps each hash according to:

```python
int(sha256((salt + conversation_hash).encode()).hexdigest()[:8], 16) / 2**32 < fraction
```

This stage uses no random generator. Selection is independent of row order and
file partitioning. A disk-backed SQLite sort produces output ordered by hash.
The current implementation holds retained rows from one shard in memory, not
the entire dataset.

Defaults and useful options:

| Preparation option | Default | Purpose |
| --- | --- | --- |
| `--repo` | `allenai/WildChat-1M` | Source dataset |
| `--revision` | `7d6490e462285cf85d91eabea0f9a954fbddcd1f` | Pinned dataset snapshot |
| `--shards` | `0,7` | Selected numeric indices; `all` selects every shard |
| `--languages` | `all` | All labels, or a comma-separated case-insensitive list |
| `--min-messages`, `--max-messages` | `4`, `20` | Inclusive conversation message-count limits |
| `--sample-fraction` | `0.05` | Hash-based sampling fraction, in `(0, 1]` |
| `--sample-salt` | `promptwork-v1` | Changes the deterministic hash sample |
| `--out-dir` | `data/wildchat` | JSONL and manifest location |
| `--max-workers` | `4` | Download concurrency |
| `--force` | Off | Overwrite an existing preparation output |

The example writes:

```text
data/wildchat/
  wildchat_all_7d6490e4_s0-7_f0.05.jsonl
  wildchat_all_7d6490e4_s0-7_f0.05.manifest.json
```

Each JSONL line has `conversation_hash`, the original `language` label, and
`turns`; each turn retains only `role` and `content`. The filename includes
languages, revision prefix, shards, and fraction. Other filters and the salt are
recorded in the manifest; conflicting parameters at the same filename require
`--force` or a different output directory.

A matching output/manifest with a valid output checksum is skipped before Hub
access. Preparation prints the 15 most frequent scanned labels with written
counts. The manifest stores parameters, scanned/written totals, counts for the
30 most frequent scanned labels, exact processed filenames, sizes, parquet
SHA-256 checksums, output checksum, versions, and a UTC timestamp.

`--languages all --sample-fraction 1` can produce a large file. Two selected
shards are a partial source sample, not automatically a representative sample of
the entire dataset.

### 3. Score the local file

```sh
python examples/wildchat_run.py \
  --input data/wildchat/wildchat_all_7d6490e4_s0-7_f0.05.jsonl \
  --languages all \
  --top-languages 5 \
  --n-per-language 25 \
  --seed 42 \
  --no-text
```

There is no dataset streaming or download in this step. The runner resolves
neural models using `snapshot_download(..., local_files_only=True)` and loads
the local snapshot. A missing cached snapshot causes an error. A local model
directory can also be passed through `--model`.

With `--languages all`, the runner picks the K most frequent labels in the input
file before applying turn-count limits. Ties are resolved alphabetically.
Explicit comma-separated labels bypass the top-K choice. For each language it
then filters message count, sorts by conversation hash, and samples with:

```python
random.Random(f"{seed}:{language}").sample(candidates, n_per_language)
```

If fewer candidates remain, it takes all and prints that fact. Original labels
are preserved in outputs. The language field is the conversation's most frequent
detected language, not a guarantee that every message uses that language.

| Scoring option | Default | Purpose |
| --- | --- | --- |
| `--input` | Required unless `--toy` | Prepared local JSONL |
| `--languages` | `all` | Top-language selection or explicit labels |
| `--top-languages` | `5` | Number of most frequent input labels when using `all` |
| `--n-per-language` | `25` | Maximum selected conversations per language |
| `--seed` | `42` | Deterministic per-language sampling seed |
| `--min-turns`, `--max-turns` | `4`, `20` | Inclusive number of messages, not user/assistant pairs |
| `--model` | `Qwen/Qwen3-Embedding-0.6B` | Cached neural model name or local directory |
| `--max-seq-length` | `512` | Model token-length cap; long chunks/anchors may be truncated |
| `--run-dir` | New UTC timestamp under `results/` | Destination; must not already exist |
| `--no-text` | Off | Leave CSV text prefixes empty |
| `--toy` | Off | Use built-in synthetic input and hashing embeddings |

The runner evaluates seven configs: `both` and `user_only`, each with `none`,
`first_user`, and `previous_assistant`, plus `assistant_only|paper`. Embeddings
are cached across configs within a dialogue and cleared between dialogues.

## Output artifacts and how to read them

Every run gets its own directory:

```text
results/<UTC timestamp>/
  wildchat_scores.csv
  wildchat_turns.csv
  selected_hashes.txt
  run_manifest.json
  toy_input.jsonl       # Toy runs only
```

`wildchat_scores.csv` contains one row per dialogue/config, with conversation
ID, language, total message count, role counts, total gain, user gain, assistant
gain, and user share. The `conversation_id` CSV column contains the prepared
conversation hash.

`wildchat_turns.csv` contains conversation ID, language, config, original turn
index, role, chunk counts, mean final weight, gain, cumulative gain, and the
first 80 content characters with newlines replaced by spaces. `--no-text`
leaves that last field empty.

Stdout reports mean total and mean user gain separately for each language and
config. For relevance-filtered user configs it also reports the fraction of
user turns with retained chunks but zero active chunks. Empty/dropped turns
are excluded from that denominator. No average across languages is printed.

`selected_hashes.txt` records each selected hash and its language.
`run_manifest.json` records the input path/checksum, language selection, seed,
message filters, model name, maximum sequence length, cached model snapshot
commit when available, every IGConfig field, dependency versions, package
version/git commit when available, norm statistics, and timestamp. A directly
supplied model directory currently has no recorded snapshot commit.

Norm statistics count unique cached strings within each selected dialogue,
across its configs; the same string in different dialogues is counted again.
CSV numeric fields are rounded to four decimals.

Data and result directories are ignored by Git. Public dataset text should stay
local. `--no-text` removes prefixes from CSVs, not from the prepared JSONL or
synthetic input file.

## Reproducibility boundaries

The same prepared input bytes, selection parameters, seed, and Python sampling
implementation produce the same chosen dialogues. Hash subsampling is also
independent of parquet row order. Tests check both properties.

Numeric scores can differ slightly across hardware, model execution backends,
and library versions. The manifest records versions but does not lock them.
The dataset revision is pinned; the model is recorded after local-cache
resolution but is not explicitly revision-pinned by the scoring CLI. A newer
cached model revision could change a later run unless the same local snapshot
is supplied deliberately.

JSONL output bytes are stable for identical records and parameters. Manifest
bytes are not expected to be identical after forced regeneration because they
include a new timestamp. Without `--force`, an idempotent skip preserves both.

The prepared JSONL is loaded into memory for selection. Preparation uses a
bounded source-processing strategy, but the scorer needs further work for very
large local exports. Duplicate selected hashes currently raise an error during
preparation rather than being silently merged.

## Tests

Install both `dev` and `data` extras to run the complete suite:

```sh
python -m pytest -q --tb=short
python -m py_compile examples/prepare_wildchat.py examples/wildchat_run.py
```

The tests require no network or model downloads. They cover:

- Fast/reference agreement, nonnegative gain, telescoping, raw-vector updates,
  decreasing gains for repetition, and unchanged state for zero weights.
- Segmentation, empty/short turns, deterministic hashing, and lazy imports.
- Anchors, relevance cutoffs, state-mode equivalence, disabled turns, batching,
  stripped-anchor deduplication, and nonempty-anchor tracking.
- Synthetic parquet filtering, multilingual counts, exact hash sampling,
  order/partition independence, output sorting, manifests, and idempotence.
- Exact shard patterns, pinned mocked Hub calls, and noninteractive approval.
- Deterministic per-language selection and run-artifact generation.

These checks establish implementation behavior. They do not establish semantic
validity, cross-language comparability, or end-to-end performance on real data.

## Repository map

| Path | Responsibility |
| --- | --- |
| `promptwork/__init__.py` | Public exports |
| `promptwork/core.py` | Fast covariance posterior and slow precision reference |
| `promptwork/scoring.py` | Config/results, anchors, shared-state dialogue scoring |
| `promptwork/segment.py` | Sentence/list evidence segmentation |
| `promptwork/embedders.py` | Protocol, hashing adapter, lazy neural adapter |
| `examples/check_embedder.py` | Shape/finiteness/norm check before demos |
| `examples/demo.py` | Fictional dialogue and mode comparisons |
| `examples/prepare_wildchat.py` | Compatibility wrapper for packaged WildChat preparation |
| `promptwork/loaders/` | Shared schema, reader, two-pass selection, pinned sources and fixtures |
| `demo-andrii/combined.py` | Semantic Gaussian gain plus UIG, with cached HFObserver |
| `demo-andrii/combined_support.py` | Model snapshots, candidate targets and scoring preflight |
| `demo-andrii/demo.py` | UIG-only offline scenarios or local JSONL |
| `examples/prepare_combined_models.py` | Separate manual download/check of pinned models |
| `configs/combined_pilot.json` | Local experiment preset and pinned model revisions |
| `scripts/run_real.sh` | Manual resumable runs; ONLY selects one run |
| `scripts/summarize_real.py` | Text-free numeric summaries and run timing |
| `scripts/compare_combined_runs.py` | Text-free CSV regression comparison |
| `examples/wildchat_run.py` | Local per-language selection and seven-config scoring |
| `examples/inspect_turns.py` | Local CSV inspection: weights, chunk-count correlation, and example turns |
| `tests/` | Offline mathematical, API, segmentation, and pipeline tests |
| `pyproject.toml` | Package metadata and optional dependency groups |
| `docs/TECHNICAL.md` | Full implementation, workflow, limitations, and roadmap |

The repository is organized as follows:

```text
promptwork/
├── promptwork/        # Installable library
├── examples/          # Demos, preparation, scoring, and inspection scripts
├── demo-andrii/       # UIG and combined workflow
├── scripts/           # Manual real-run tools
├── configs/           # Local experiment preset
├── tests/             # Offline test suite
├── docs/              # Technical documentation
├── README.md
├── pyproject.toml
└── .gitignore
```

Local files excluded from commits live separately: downloaded data under
`data/`, runs under `results/`, and obsolete code under `archive/`. The old
root-level streaming runner is preserved at `archive/wildchat_run.py`; earlier
root-level CSVs are preserved under `results/legacy/`. They are not the current
workflow and are not included in Git. Environment, cache and macOS metadata files are ignored as well.
The obsolete Colab notebook and upload exporter have been retired; local model
preparation, config and combined requirements remain in use.

Use the scripts under `examples/`. To inspect an existing run:

```sh
python examples/inspect_turns.py results/<run-directory> \
  --config 'both|previous_assistant' --language English
```

Quote config names in shell commands because `|` is a shell pipe. The inspection
helper summarizes weights and their relationship with chunk count and can show
turn prefixes when available. Supply a language to inspect results separately;
without it the helper combines languages. This is exploratory inspection, not
semantic validation.

## Interpretation limits

The first enabled evidence turn often has a large gain because the prior is
isotropic. Repeated evidence still has positive, diminishing gain; it is not
removed as an exact duplicate from posterior updates.

The score measures novelty relative to incorporated dialogue evidence. It does
not measure factual correctness, usefulness, truth, or novelty relative to what
the LLM already knows. A wrong statement can add a new direction and score well.

Filler does not necessarily have gain near zero. It scores low when its direction
is already well observed or its relevance weight is low. An unanchored filler
turn with a new embedding direction can have positive gain.

Embedding similarity captures topic more reliably than negation. Neither `both`
nor `user_only` distinguishes a correction from an agreement by itself. That
requires turn-type labelling and a model-relative novelty test, neither of which
is implemented.

First-user relevance can suppress legitimate topic changes. Previous-assistant
relevance can suppress corrections expressed with new vocabulary. Model choice,
embedding norms, segmentation, truncation, turn length, and the number of chunks
all affect scores. The result is a Gaussian covariance surrogate, not calibrated
real-world mutual information.

## Work left

### Next empirical steps

1. Preserve the verified shard-0 input and Gaussian-only run, and validate the
   [combined pilot](COMBINED_PILOT.md) end to end on the same local dataset.
2. Run the neural embedder check, inspect norms and truncation, then complete a
   small real-data run with preserved artifacts and manifests.
3. Label a sample of user turns as corrections, agreements, added facts,
   clarifications, repeats, filler, and topic changes. Establish annotation rules
   before using these categories as evaluation targets.
4. Compare `both` with `user_only` and all relevance anchors within each language.
   Inspect individual turns as well as distributions; do not interpret toy gains
   or mechanical user shares as evidence.
5. Evaluate models and model-specific input instructions, with explicit model
   snapshots, sensitivity to norms/parameters, and truncation measurements.
6. Examine shard-selection bias and language coverage before making population
   claims. Expand beyond the default two shards when justified.

### Research extensions

- A model-relative novelty test: assess whether a user supplied information the
  assistant would otherwise lack, rather than just a new dialogue direction.
- Explicit correction/negation and turn-type handling, validated against labels.
- Language/script-appropriate segmentation and chunk-length rules; evaluate
  comparability before aggregating across languages or scripts.
- Statistical uncertainty and sensitivity analysis for state modes, anchors,
  prior/noise settings, chunk thresholds, and embedding choices.

### Hindsight integration follow-ups (not implemented)

- One dispatcher: `python -m promptwork <cmd>`.
- Merge demo-andrii into the package and retire examples/ compatibility wrappers.
- Merge the candidate builders, explicitly resolving repeated-final-answer targets.
- One pyproject with extras instead of separate environment requirement lists.
- Consolidate duplicated model-loading conventions into one helper. The new axis
  deliberately owns its loader and does not add a helper inside observers.
- Optionally revisit placement of the portable crop fix and thin remaining
  observer-related duplication during that consolidation. The portable fix is
  already in HFObserver; no additional observer change is part of this axis.

### Engineering improvements

- A dependency lock for stronger replication; combined model revisions are
  already pinned.
- Stream accepted WildChat preparation rows directly into SQLite rather than
  retaining one shard's accepted rows; JSONL selection is already two-pass.
- Consistent duplicate-hash policy and clearer missing-language reporting. The
  manual runner skips completed runs and preserves incomplete outputs; retrying
  an interrupted scoring run still requires a new output directory.
- Stronger source provenance for uncommitted changes/local model directories,
  and machine-readable summaries retaining more than four decimal places.
- Performance measurements on real dimensions and chunk counts, plus stress
  tests for numerical stability over long dialogues.

These are remaining tasks, not features already present in the library.

## Shared data layer

The package `promptwork.loaders` is independent of metric code and imports
pyarrow/Hub only when preparing a dataset. Install `.[data]`; wheel packages
include all loader modules and `fixtures/scenarios.json`.

In memory, a conversation has `id: str`, `source: wildchat|wildfeedback|wildfeedback-curated|fixture`,
`language: str`, `turns: [{role: user|assistant, content: str, labels?: dict}]`,
and optional `meta: dict`. `read_jsonl(path, languages=None, min_turns=None,
max_turns=None, limit=None)` streams validated rows and names file and line on
errors. Old JSONL retains exactly `conversation_hash`, `language`, `turns`;
new source/meta/labels are optional. Missing source means WildChat. Text is not
stripped or translated. Unsupported roles and null content are validation errors.

Selection pass one retains only IDs, languages and message counts. Top-language
counts are computed before message filtering. Within a language, candidates are
hash-sorted and sampled with `random.Random(f"{seed}:{language}").sample`.
Pass two loads only selected dialogue texts and restores sample order. Memory is
O(number of compact records + selected text), not O(all conversation text).
The compatibility script exports the old selection return shape for callers.

### Sources and preparation

- WildChat: `allenai/WildChat-1M` at
  `7d6490e462285cf85d91eabea0f9a954fbddcd1f`, default shards 0,7, fraction .05,
  salt `promptwork-v1`. Preparation code and SQLite hash sorting moved unchanged
  from `examples/prepare_wildchat.py`; that file is now a compatibility wrapper.
- WildFeedback: only `sat_dsat_annotation` from `microsoft/WildFeedback`.
  Original source JSON-array commit:
  `8b1a3e530b949d6aacfad6ba8912e209a05bc846`. Converted parquet commit:
  `33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc`, exact file
  `sat_dsat_annotation/train/0000.parquet` (565,097,030 bytes). Both commits and
  input/output SHA256 values are recorded. Size is printed before download;
  `--yes` authorizes the sub-5-GB file. Preparation stops above 5 GB.
- Fixtures: seven original synthetic dialogues, four with candidates/correct and
  three Ukrainian accounting toy dialogues. `load_fixtures()` returns fresh
  objects. Both scenario runners and the Gaussian toy runner use this one file;
  the old scenario JSON and inline toy copy have been removed.

WildFeedback rows are streamed in batches within row groups. `UtterranceId == 0`
(double r) starts a conversation; open state survives group/file boundaries.
Validation requires contiguous UtterranceId, TurnId growing per user/assistant
pair, alternating User/Agent roles, complete exchanges and nonempty content.
Failures are counted with reasons and reported rather than silently dropped.
IDs are the first 32 hexadecimal SHA256 characters of UTF-8 JSON arrays of
`[role, content]` pairs, `ensure_ascii=False`, separators `(',', ':')`. Labels do
not affect IDs. Language is English from the dataset card, not a detected field.
Duplicate selected content IDs are deduplicated and counted. `meta.domain` is the
most frequent non-null Domain (first encountered breaks a tie).

Each row keeps labels as given: State→state, Intent→intent, Domain→domain,
Preceeding→preceding, Satisfaction→satisfied, Disatisfaction→dissatisfied,
Satisfaction-Justificiation→satisfaction_reason, and
Dissatisfaction-Justificiation→dissatisfaction_reason. Reason strings are parsed
as JSON lists; nullable domain/preceding remain null, raw State case is retained.
Summary is omitted. Labels are never filters or scoring inputs; there is no
`--only-dissatisfied` option or label-analysis run.

Defaults: 4–20 messages, sample fraction .05, salt `promptwork-v1`.
Content-hash sampling is deterministic and independent of file order. Outputs
are SQLite-sorted by ID, checksummed and accompanied by a manifest. A matching
output/checksum/parameter set skips work unless `--force` is specified.

### Reproduce the English runs

```sh
python -m promptwork.loaders prepare wildchat --languages English --yes
python -m promptwork.loaders prepare wildfeedback --yes
python examples/prepare_combined_models.py --config configs/combined_pilot.json
python examples/wildchat_run.py --input data/wildchat/wildchat_english_7d6490e4_s0-7_f0.05.jsonl --languages English --n-per-language 100 --no-text
python examples/wildchat_run.py --input data/wildfeedback/wildfeedback_English_33d02fbd_f0.05.jsonl --languages English --n-per-language 100 --no-text
```

If the Hub cache is deliberately partial, pass `--model` with the pinned local
embedding snapshot path. The combined configuration pins Qwen3-Embedding-0.6B
at `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` and Qwen2.5-0.5B-Instruct
at `7ae557604adf67be50417f59c2c2f167def9a775`. Transformers >=4.51 supports
the requested Qwen embedding path; older environments should explicitly select
`paraphrase-multilingual-MiniLM-L12-v2`. Baseline toy comparisons use their frozen
environment; neural values can vary across hardware/library versions.

For each prepared JSONL, create a local prefix file containing its first 200 lines
(without changing the prepared file), then run:

```sh
python demo-andrii/combined.py --jsonl PREFIX.jsonl --language English --limit 200 --select top --screen-top 20 --real --no-text
```

The prefix defines the requested first-200 window; combined retains its existing
candidate eligibility and sorted seeded selection within that window. Its
last-assistant target is a proxy, not verified correctness. `demo-andrii/demo.py`
now reads local data using `--jsonl PATH --limit N`; the unpinned WildChat-4.8M
streaming loader was removed. The candidate builder remains in pwmeter.

The first complete annotation reconstruction counted **88,920 conversations**
across 1,017,754 rows, with **15 validation failures (empty content)** and 88,905
valid conversations. Default filtering/sampling wrote 4,061 dialogues. This is an
observed full-file count, not an assertion of equality with the card's 148,715.
The first 1,000 converted rows exactly matched a bounded read of the pinned
source JSON; the local manifest records this check. Annotation parquet SHA256:
`e5e0c0458cdd6763a1e778cd81ecfebc8e83430451a6910b1fdc1a43794bc6c1`.

### Cleanup verification and manual comparison

Both offline suites currently pass: **133 root tests and 6 demo-andrii tests**.
HFObserver now owns negative-count cache restoration, including the
negative-only API regression test. There is no second scoring implementation.
`validate_observer` and its full-forward oracle remain as preflight/test checks.

Removed JSON fields: `review.jsonl.observer_scores_after_prefix` and
`run_manifest.json.observer_truncation` (prefixes, prefixes_over_limit,
max_untruncated_length). Candidate probability states, preflight diagnostics,
embedding statistics and all CSV columns remain. See the
[pilot regression instructions](COMBINED_PILOT.md#cleanup-regression-check).
The slow Gaussian reference, toy observers,
fixtures, compatibility wrappers and active standalone CSV outputs are retained.

Safe command checks (no model loading):

```sh
python -m promptwork.loaders prepare wildchat --help
python -m promptwork.loaders prepare wildfeedback --help
python -m promptwork.loaders score --help
python demo-andrii/combined.py --help
python demo-andrii/demo.py --help
python examples/prepare_combined_models.py --help
bash scripts/run_real.sh --help
```

Downloads and real-scoring commands elsewhere in this guide are manual, not
part of offline verification. Optional neural imports remain lazy in the core.

## Hindsight axis

For a logged assistant answer `y` immediately followed by user message `o`:

```text
A_j = log p_theta(y_j | x, hindsight(o), y_<j)
    - log p_theta(y_j | x, y_<j)
```

Every response token contributes. Units are nats; log_ratio_sum, mean_A and
mean_abs_A also have `_bits` variants (divide by ln(2)). log_ratio_sum is NOT a
KL: logged responses are off-policy, not samples from the measuring model.
The axis measures how informative a follow-up is for a specific answer under a
specific model. When that model authored the answer this is its view of its own
answer; here logs often come from other, stronger models. It does not measure
factual novelty, correctness, usefulness or value to a provider.

History drops empty messages, keeps the last K=5, drops leading assistant
messages, and must alternate starting/ending with user. Empty responses and
invalid histories are skipped; empty follow-ups remain. Original msg_index
matches Gaussian TurnScore.index; user_turn_no counts original user messages,
including empty ones, and matches observer-UIG numbering.

A single assistant message adds the neutral HINDSIGHT_TEMPLATE before the
chat-template generation prompt. The template is recorded in the manifest;
there is no template switch. Reference: arXiv:2603.12273 and
https://github.com/lasgroup/user_interactions (Apache-2.0). Chat rendering attempts
enable_thinking=False with TypeError fallback. Both contexts use
add_special_tokens=False and left truncation (2048 IDs). Response text is
rstripped, EOS appended, then right-truncated (512 IDs); long responses can lose
EOS at the cap. Base/hindsight response IDs must be exactly identical. No initial
tokens are ignored.

The lazy HF backend loads only a local snapshot, with seed, float32, eval/no_grad
and MPS-if-available/CPU default. Batches have left-padded contexts, right-padded
responses and explicit mask-derived position IDs. Only response prediction hidden
states reach lm_head, in chunks of 32 actual tokens; full-sequence vocabulary
logits are never materialized. --preflight compares variable-length batches with
individual scores at rtol=atol=1e-4. No model was run during implementation.

CSV records IDs/source/language/indices, n_tokens, log_ratio_sum, mean_A,
mean_abs_A, sum_pos, signed sum_neg, frac_abs_gt_tau (strictly > tau=.1 nats),
max_abs_A, base_nll_mean and the three bits variants. n_truncated counts removals
from both main prompts plus response once; prompt_truncated/response_truncated
are booleans. With --null-control, a deterministic real follow-up from another
interaction is used, preferring another conversation and never self-pairing.
mean_A_null, mean_abs_A_null, frac_abs_gt_tau_null (all tokens, same strict tau)
and specificity=mean_abs_A-mean_abs_A_null are added, reusing existing null-pass
log probabilities with no extra model passes. Their definitions/columns are
recorded as CSV schema version 2 in the manifest. Older outputs without this
schema need a new run directory rather than being silently resumed. A single
interaction has empty null fields and a recorded null_unavailable count. Null
prompt truncation is counted separately. Labels never enter scoring or filtering.

Template wording and model capability affect results: small models may use the
follow-up poorly. Null control helps diagnose nonspecific changes, not correctness.
Consider specificity and base NLL together; a single score is not a semantic
verdict. Unlike the original paper's setup, we measure without training,
generation or sampling, cap responses at 512 tokens, and substitute another real
logged follow-up for the null control.

Selection reuses loaders.selection with Gaussian defaults top_languages=5,
messages=4–20 and the same language/N/seed rule. selected_hashes.txt is identical
in format/order. --dump-advantages saves only numeric advantages/offsets, no
text or token IDs. Manifest records the fixed template (never instantiated text),
model snapshot/path, limits/K/tau/seed, selection/input checksum, versions/Git,
precision/device, preflight, counts and wall time. Existing run directories require
--force; only owned outputs are replaced, unrelated files are preserved.

Prepared manual commands (NOT executed):

```sh
SMOKE=1 PYTHON=.venv/bin/python DEVICE=mps \
  bash scripts/run_sdpo.sh results/sdpo/smoke
N=100 PYTHON=.venv/bin/python DEVICE=mps \
  bash scripts/run_sdpo.sh results/sdpo/pilot
python scripts/summarize_sdpo.py results/sdpo/pilot
```

SMOKE sets N=10 plus preflight. Use new directories or resume matching completed
runs; incomplete runs need a new directory. DEVICE=cpu is supported; unset DEVICE
lets the backend choose. Main model is Qwen/Qwen2.5-0.5B-Instruct at
7ae557604adf67be50417f59c2c2f167def9a775, resolved cached-only. Local snapshot:
999,586,347 bytes total, 988,097,824 bytes of weights; no download needed.
SECOND_MODEL=1 requires SECOND_MODEL_REPO and full SECOND_MODEL_REVISION; a missing
snapshot stops execution before scoring. No second model was selected here.

SUMMARY.md groups each model/run by source, reporting counts, wall time,
mean/median/p10/p90, specificity/share >0 and truncation share, without text,
decoded tokens or conversation IDs. Current local suites: 133 root, 6 Andrii;
the tokenizer-only test skips when its local cache/dependency is absent. Existing
Gaussian/UIG metric code and observers are unchanged. The consolidation TODOs
are listed under Work left.

### Hindsight summary diagnostics

Per model/run and source, SUMMARY.md includes mean/median paired differences
mean_A - mean_A_null and frac_abs_gt_tau - frac_abs_gt_tau_null, plus specificity.
Prompt-truncated and response-truncated shares are separate (the union is also
shown). Specificity mean, median and share >0 are repeated after excluding any
interaction with either truncation flag. Missing null controls remain missing;
valid-pair counts are shown rather than imputing zeros.

Conversation-cluster bootstrap uses 2000 repetitions, NumPy seed 42, and 95%
percentile intervals for mean specificity, mean paired mean_A difference and the
share specificity >0. Whole conversations are sampled with replacement, retaining
all their interactions and targeting the interaction-weighted estimate (not the
mean of conversation means). Each interval prints its eligible conversation
count and is marked UNRELIABLE below 30. Intervals are conditional on the observed
sample and fixed null pairing; no scoring or null reassignment is repeated.

Spearman(specificity,n_tokens) and Spearman(specificity,base_nll_mean) use NumPy
average ranks for ties and matching available pairs only. Constant ranks or fewer
than two pairs produce an explicit undefined result, not zero. No dependency was
added. With a small model, specificity near zero or negative is a possible outcome
and is reported as is; neither clipping nor a positive-specificity requirement
is applied to measurement outputs.

Preflight records passed/failed, rtol/atol and max_abs_difference in the manifest,
including numerical failures. If setup/comparison cannot complete, difference is
null and error_type is recorded without input text. SUMMARY shows the outcome;
not-requested preflight is explicitly shown as not run. Requested preflight also
runs when no interactions were selected. Failure stops CLI scoring and gives a
nonzero smoke-run exit. Full-run defaults, template, model, limits, tau and all
existing metric definitions are unchanged.

## Combined three-axis run

`python -m promptwork.loaders prepare wildfeedback-curated` prepares the paper's
context-only `wildfeedback` subset at converted revision
33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc (`wildfeedback/train/0000.parquet`, ~78 MB).
Only conversations is read, never chosen/rejected. Role/empty-message cleaning is
followed by filters: >=3 messages, <=100000 total characters, <=4096 per assistant
message and at least one valid hindsight interaction. IDs hash canonical role/text
pairs; output language is English. Size, checksum and stage counts are recorded;
existing output requires --force. The older `wildfeedback` source hash-samples
annotated WildChat dialogues; it is NOT the curated subset used by the paper.

`combined.py --hindsight --no-text` appends hs_mean_A_bits, hs_mean_abs_A_bits,
hs_mean_abs_A_null_bits, hs_specificity_bits, hs_n_tokens and hs_truncated AFTER
all original columns. It shares the loaded observer model/tokenizer and computes
hindsight only after UIG, only on judged conversations, with unchanged K=5,
EOS/template and 2048/512 limits, batch size 1. Join is by 1-based user-turn count;
first turns/invalid interactions stay empty. Null control uses other judged
interactions, preferring another conversation; fewer than two judged conversations
leave null columns empty. No extra measuring model is loaded.

three_axes.png uses total sem_bits/UIG/hindsight, old thresholds, fixed alphabetical
tab10 colours, hollow truncated points, counts/correlations and a missing-value
footnote. quadrants.png and default CSV/review/selected artifacts stay identical.
Only aggregate eligibility counts are added to stdout. HS mean/median/correlation,
coverage and dtype/device/GPU/version/path metadata are in the manifest; only its
special EOS token string is recorded, never decoded dataset tokens. Legacy
selected/review texts stay private. --no-text blanks stdout/CSV user text and
suppresses input-bearing exception details.

Observer dtype accepts float32 (default), float16/bfloat16; embeddings stay float32.
Non-float32 observer preflight is explicitly skipped. Finite guards name the
conversation; cached Qwen2.5 tokenizer tests preserve old prompt IDs. Models and
dtypes are NOT directly comparable. With --hindsight, final CSV is written after
both figures; an incomplete directory without CSV needs a fresh output folder.

The output-free colab/combined.ipynb uses Qwen3-4B, the pinned Qwen3 embedding model,
and the same 200-line input windows and arguments as scripts/run_real.sh:
--limit 200 --select top --screen-top 20 --seed 42 --language English. LIMIT is a
random eligible sample size, not a prefix length. Authorized local /content
windows are never printed. The notebook installs no project, selects CUDA BF16
on capability >=8 (otherwise FP16), skips an existing CSV, and displays only PNGs
and numeric summaries. Upload the source ZIP plus both prepared JSONL files;
source archiving and GPU execution are manual, not part of offline verification.

### Synthetic hindsight positive control

The packaged `hindsight/controls.json` contains twelve invented English cases,
each with exactly one marked error and four follow-ups: correction, same_topic,
unrelated and thanks. Run `python -m promptwork.hindsight.controls --model
<local-snapshot> --device cuda --dtype float16 --run-dir <new-directory>`.
Only local weights are loaded. The existing fixed template, 2048/512 token limits,
EOS rule and response-only float32 log-softmax are reused; no metric defaults change.
Fast-tokenizer offsets align the marked substring to retained response tokens;
missing, truncated or ambiguous spans are skipped and reported in the manifest.
EOS is excluded from the error and other localization groups; overall mean_A and
mean_abs_A retain the main pipeline's EOS inclusion. Localization is
mean_A_error_tokens - mean_A_other_tokens. Lower localization under correction is
the expected direction. The project's own pre-set criterion (not from literature)
is at least 10/12 paired wins against each of unrelated and same_topic, with all
12 cases scored; skipped cases cannot shrink the denominator. The summary also
reports paired wins for larger mean_abs_A against all three controls, plus mean
and median metrics in nats and bits. controls_manifest.json records template,
model path, dtype/device/GPU, limits, versions, mapping counts and skips.

Use combined.py's `--embed-batch-size 1` instead of rewriting combined_support.py
in Colab. The default is unchanged at 32, and models.embedder.batch_size records
the effective setting in run_manifest.json.

The controls run adds an `empty` follow-up without editing the invented cases,
to measure the effect of the fixed hindsight block alone.
Pass `--dump-tokens` to write synthetic-only `controls_tokens.csv` (including
separately flagged EOS rows), then run `python scripts/analyze_controls.py --input
<run-dir>/controls_tokens.csv` for position buckets, prefix-drop/raw/NET localization,
paired sign counts, length correlations and error-token diagnostics.
The resulting `controls_exploratory.md` is EXPLORATORY and separate from the
PRE-REGISTERED four-follow-up summary and its unchanged 10/12 criterion.
