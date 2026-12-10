# PROMPTWORK

PROMPTWORK measures user contributions in multi-turn dialogues along three axes:
Information Gain (Gaussian embedding novelty), Forward Influence (movement toward a
reference answer), and Hindsight Influence (how a follow-up changes a model's assessment of
the preceding answer). They measure different quantities; none alone establishes
correctness or the value of a user's contribution.

All implementations now live in one Python package. The CLI prepares data,
selects conversations, runs the chosen axes, and writes a common numeric user-turn
table. No training is performed. See [TECHNICAL.md](docs/TECHNICAL.md) for formulas,
defaults, selection rules and limitations.

## Install

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,data,analysis]'
```

For neural scoring, also install `pip install -e '.[neural]'`. NumPy is the only
required dependency for the core Python API; neural imports are lazy. Dependencies
are declared only in `pyproject.toml`.

## Offline first run

```sh
python -m promptwork score --axes information-gain --toy --no-text --run-dir results/information-gain-toy
python -m promptwork score --axes forward --toy --no-text --run-dir results/forward-toy
python -m promptwork score --axes information-gain,forward,hindsight --toy --no-text --run-dir results/three-toy
python -m promptwork summarize results/three-toy
```

Toy embedding/forward/backends demonstrate execution only; their numbers have no
semantic interpretation. Use a new run directory, or `--resume` for a matching
completed scoring run. The default score command selects Information Gain + Forward;
`--axes` explicitly selects any nonempty subset. The Gaussian-only command keeps
the existing seven-config comparison; joint runs use one `IGConfig`.

## Python API

```python
from promptwork import HashingEmbedder, IGConfig, score_dialogue

turns = [
    {"role": "user", "content": "Describe a fictional blue planet."},
    {"role": "assistant", "content": "The fictional planet has two small moons."},
]
result = score_dialogue(turns, HashingEmbedder(), IGConfig())
for turn in result.turns:
    print(turn.index, turn.role, turn.information_gain_nats)  # IG for this turn, in nats
```

Gaussian results contain only turn index, role and IG; dialogue totals, role
shares and chunk diagnostics are no longer returned. The implementation is under
`promptwork.gaussian`; Forward Influence lives in `promptwork.forward`.

## Prepared data and real scoring

Dataset preparation is the explicit online step; scoring uses local cached models.
Nothing in source selection singles out one language. Language-specific limitations
of embeddings and segmentation still apply.

```sh
python -m promptwork prepare wildchat --languages English --shards 0,7 --yes
python -m promptwork prepare wildfeedback-curated --help
python -m promptwork prepare models --config configs/combined_pilot.json --download
python -m promptwork prepare models --config configs/combined_pilot.json --check-only
```

WildChat is pinned to `7d6490e462285cf85d91eabea0f9a954fbddcd1f`; set `HF_TOKEN`
if authentication is needed. The existing `wildfeedback` source reconstructs
annotated conversations; `wildfeedback-curated` uses the paper's curated
`wildfeedback` subset. Neither preference answers nor labels are scoring targets.
See the [pilot instructions](docs/COMBINED_PILOT.md) for a complete scoring command.

`turns.csv` has shared conversation/message keys and numeric axis columns.
The Gaussian runner writes only this score table, without separate dialogue
scores, chunk statistics or cumulative gains.
Forward and Hindsight both report signed mean A and mean |A| in bits per token:
`forward_bits_per_token`, `forward_abs_bits_per_token`,
`hindsight_bits_per_token`, and `hindsight_abs_bits_per_token`.
Forward scores the explicit `reference_answer` stored in each JSONL record;
without it, subsequent user turns have `no_reference`. Hindsight scores the
preceding assistant reply. There is no automatic last-answer fallback. Both share one model, tokenizer and token scorer.
There is no candidate softmax, answer prefix or independent context truncation.
With K=5, contexts and full responses must fit the configured token limits;
otherwise scores stay empty and a `*_skip_reason` explains why. First user turns
have only Information Gain. The three-panel figure compares the signed means;
absolute means are retained in the CSV for comparison. Null controls and automatic
labels are removed. The hindsight template remains unchanged.
Prepared evaluation JSONL can include a nonempty `reference_answer` at dialogue
level and a boolean `turns[].labels.contribution` on user messages. Omit missing
references and undecided labels; missing labels are not negative labels.
The reader preserves both fields, the selected-dialogue snapshot retains them,
and HTML reports display embedded contribution labels without a second file.
Binary labels never enter the metric formulas. Changing labels or references
changes the input checksum, so completed runs cannot silently resume against it.

Selected-dialogue JSONL still contains text and must stay local. Exact dialogue
selection is reproducible; floating-point results can differ across hardware, dtype and library versions.

## Score the synthetic dialogues

The dataset is [data/synthetic_dialogues.jsonl](data/synthetic_dialogues.jsonl):
12 invented cases, four three-exchange variants each, 48 dialogues and 144 user
turns. It uses exactly the same JSONL schema and score command as real dialogues.

```sh
python -m promptwork score --axes information-gain,forward,hindsight \
  --input data/synthetic_dialogues.jsonl --language English \
  --limit 48 --select all --seed 42 --toy --run-dir results/synthetic-toy
```

For neural scores, replace --toy with --real and provide --model /path/to/local/snapshot,
--device, --dtype and --embed-batch-size as for any other input. Both models must
already be cached. Run summarize on the resulting directory to write report.html.
All model axes use the same CLI and selection defaults.
Use --limit 48 --select all to score every synthetic variant. --resume checks the
same parameters and input-file hash; there is no separate controls command.

Variants are correction, same_topic, unrelated and thanks, recorded in each
record's meta alongside scenario_id and error_text. The shared correct final
answer is scripted in all four variants: this tests metric behaviour against a
common reference, not whether filler causes real models to correct themselves.
The old localization runner and its 10/12 criterion report are retired.

## Read results beside the dialogue

```sh
python -m promptwork summarize results/synthetic-qwen05-v1
```

Open report.html in that directory in a browser. It works offline without extra
libraries: choose a dialogue in the list or click its labelled point on the
rotatable 3D plot. Each user message shows all five scores and skip reasons;
assistant replies remain visible for context. Raw source labels remain available in a collapsed section.

Each dialogue has a table of summed user-turn scores. The 3D plot
uses summed user Information Gain and sums of the Forward/Hindsight turn means;
the chart uses absolute model scores and scales starting at zero. These unweighted sums are not a
whole-dialogue log-likelihood or KL and depend on the number of scored turns.
Missing values are not zero-filled. Partial sums use hollow points; dialogues
without all three coordinates remain in the list, outside the plot.

The report contains full private texts: keep it local. No new SUMMARY.md is
written; existing Markdown summaries and score files are preserved. Models are
not rerun. The report joins selected_dialogues.jsonl with turns.csv by id and
msg_index; metadata from the original input is used only after checksum validation.

## Where things live

```text
promptwork/                    Python package
  gaussian/                    Information Gain: posterior, weighting, segmentation
  forward.py                   Forward: target and before/after contexts
  hindsight.py                 Hindsight: target, fixed template and contexts
  interactions.py              Shared interaction record and history window
  token_scoring.py             Shared token probabilities, means and length limits
  models.py                    Shared offline model loading
  loaders/                     JSONL schema, reader, selection, dataset preparation
  pipeline.py                  Runs the axes and joins results by user turn
  reporting.py, plotting.py    Tables, summaries and figures
  __main__.py                  python -m promptwork
data/                          synthetic_dialogues.jsonl is tracked; other datasets are local
configs/                       Run parameters
examples/                      API examples and the local dialogue viewer
scripts/                       Manual scorer diagnostic
tests/                       Offline tests
docs/                        Technical details and pilot instructions
```

Forward is the implementation in [promptwork/forward.py](promptwork/forward.py).
Its counterpart is [hindsight.py](promptwork/hindsight.py); both reuse
[interactions.py](promptwork/interactions.py) and
[token_scoring.py](promptwork/token_scoring.py). Models are
loaded by models.py and runs are coordinated by pipeline.py. Dataset files live
outside metric implementations. Only data/synthetic_dialogues.jsonl is tracked in data/; all other data files
and results/ remain ignored. Local notebook/viewer changes are maintained separately.

Next: build a labelled development/test dataset, finish numerical comparison with
the authors' scorer, investigate the positive control, and validate each axis
against pre-specified expectations. Do not infer validity from agreement between
axes alone. No evaluation model or dataset download is run by the tests.

## Read and select dialogues locally

Open [examples/review_dialogues.html](examples/review_dialogues.html) directly in
a browser (double-click; no server, install, Docker or model). Choose the prepared
curated JSONL, read full conversations, and mark Include / Exclude / Later with
optional notes. The default seeded shuffle is repeatable but is not the Python
pipeline sampler; message/user-turn indices are shown. A local viewer may still
show its legacy candidate-eligibility indicator; the scorer no longer uses it.
The file is indexed in 1 MiB chunks; only the current dialogue is decoded.

Decisions autosave when the browser permits file-page storage; export the JSON at
the end of each session. To resume, open the same JSONL and import that JSON; newer
local decisions are retained. Source size/CRC32 detects accidental file changes
(it is not a cryptographic manifest). Exported `selected_hashes.txt` contains only
included hashes and languages; decision JSON includes notes but no dialogue texts.
Source data stays unchanged, and the page makes no network requests.
