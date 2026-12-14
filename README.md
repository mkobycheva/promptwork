# PROMPTWORK

PROMPTWORK scores user messages in multi-turn human–LLM dialogues along three
axes:

- **Information Gain (IG):** how much a message reduces uncertainty in a
  Gaussian model of dialogue embeddings.
- **Forward Influence:** how the message changes a measuring model's support
  for an explicitly supplied reference answer.
- **Hindsight Influence:** how a follow-up changes the measuring model's
  support for the preceding assistant answer.

The axes measure different quantities. None alone establishes that a message
is useful or factually correct. The toolkit does not train a model. See
[Technical guide](docs/TECHNICAL.md) for definitions and limitations.

## Install

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[analysis,neural]'
```

For offline tests, install `.[dev,analysis]` instead. The core Gaussian API
requires only NumPy; neural dependencies are loaded when needed.

## Input

Create a UTF-8 JSONL file with one dialogue per line. The required fields are
`conversation_hash`, `language`, and `turns`; each turn has `role` (`user` or
`assistant`) and `content`. A nonempty dialogue-level `reference_answer`
enables Forward. User-turn `labels.contribution` is an optional boolean displayed
in the HTML report; it does not enter the score calculation. `source` can be
`wildchat`, `wildfeedback`, `wildfeedback-curated`, or `fixture` and defaults to
`wildchat`.

```json
{"conversation_hash":"example-1","source":"fixture","language":"English","reference_answer":"The result is 4.","turns":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"The result is 5."},{"role":"user","content":"Please check the arithmetic.","labels":{"contribution":true}},{"role":"assistant","content":"The result is 4."}]}
```

The `data/` directory is ignored by Git; the package does not require a
bundled dataset. Use `source: "fixture"` for an independent dialogue that did
not come from one of the supported source datasets.

## Score a dialogue file

Use local, already downloaded snapshots of a causal language model and an
embedding model. The two influence axes share the causal model and tokenizer.
Scoring runs offline and does not download model weights.

```sh
python -m promptwork score \
  --axes information-gain,forward,hindsight \
  --input data/my_dialogues.jsonl --language English \
  --limit 50 --select all \
  --real --model /path/to/causal-model \
  --embed-model /path/to/embedding-model \
  --device cuda --dtype bfloat16 \
  --max-prompt-tokens 8192 --max-response-tokens 2048 \
  --run-dir results/my-run
```

Run once per language. `--select all` evaluates both influence axes for every
selected dialogue. Inputs are filtered by `--min-turns` and `--max-turns`
(defaults: 4 and 40 messages). The last five nonempty history messages are
selected for each comparison by default. If either complete prompt or target
answer exceeds a limit, the affected score is skipped with a reason; text is
not silently truncated. Forward also skips when `reference_answer` is absent.
The first user message receives only an IG score.

To check the pipeline without models, use `--toy` instead of `--real` and omit
model flags. Toy scores are **not semantically meaningful**. The command also
accepts packaged fictional fixtures if `--input` is omitted.

```sh
python -m promptwork score --axes information-gain,forward,hindsight \
  --input data/my_dialogues.jsonl --language English \
  --limit 1 --select all --toy --run-dir results/toy-run
```

This scores the input shown above with fake backends. Without `--input`, the
command uses packaged fictional fixtures for a basic pipeline check.

## Reproduce the published scoring setup

The repository includes `configs/paper_scoring.json` with the pinned Qwen
language model and embedder revisions and the scoring parameters used for the
paper runs. Download the published evaluation JSONL files from the project
dataset on Hugging Face when they are available, retaining their original
contents. Then cache the two model snapshots and score each language
separately:

```sh
python -m promptwork prepare models --config configs/paper_scoring.json --download
python -m promptwork score --axes information-gain,forward,hindsight \
  --config configs/paper_scoring.json --real \
  --input data/EVALUATION_FILE.jsonl --language English \
  --run-dir results/paper-english
```

Replace `EVALUATION_FILE.jsonl` with a downloaded dataset file. Repeat the
scoring command with `--language Ukrainian` and a different `--run-dir` for
Ukrainian dialogues. The configuration uses CUDA and bfloat16; other hardware
or precision may change numerical results. `--select all` scores every eligible
dialogue, up to the configured limit of 50 per language. Forward requires a
`reference_answer` in each dialogue; without one, it records a skip rather
than scoring the logged final response. The recorded input SHA-256 in
`run_manifest.json` identifies exactly which dataset version a run used.

The dataset release is separate from this code repository. To reproduce a
particular published table exactly, use the same dataset revision and compare
its checksum, model revisions, parameters, and software versions with the
corresponding run manifest. The current repository contains neither the
evaluation dialogues nor their result tables.

## Outputs and HTML report

Each run writes `turns.csv`, `selected_dialogues.jsonl`, `run_manifest.json`,
`selected_hashes.txt`, and `run.log`. `turns.csv` has one row per user message,
with IG in bits, signed Forward/Hindsight scores in bits per target token,
and skip reasons. The selected-dialogue snapshot
contains the full private texts.

```sh
python -m promptwork summarize results/my-run
```

This writes a self-contained `report.html` with dialogue texts, per-turn
scores, dialogue summaries, and an interactive 3D chart. It reads saved
results and does not run a model or make network requests. Dialogue totals in
the report are sums of available user-turn scores; they are descriptive and
depend on the number of scored turns.

## Repository layout

```text
promptwork/   Metric implementations, JSONL reader, scoring CLI, HTML reporting
tests/        Offline tests using small fixtures and fake model scores
examples/     Optional Python API examples
docs/         Current technical guide
configs/      Pinned paper scoring parameters
```

For available flags, run `python -m promptwork --help` and
`python -m promptwork score --help`. Dataset preparation and model-cache commands
remain available through `python -m promptwork prepare --help`.
