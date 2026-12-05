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
Forward scores the full last assistant reply as a reference proxy; Hindsight
scores the preceding reply. Both share one model, tokenizer and token scorer.
There is no candidate softmax, answer prefix or independent context truncation.
With K=5, contexts and full responses must fit the configured token limits;
otherwise scores stay empty and a `*_skip_reason` explains why. First user turns
have only Information Gain. The three-panel figure compares the signed means;
absolute means are retained in the CSV for comparison. Null controls and automatic
labels are removed. The hindsight template remains unchanged.
Selected-dialogue JSONL still contains text and must stay local. Exact dialogue
selection is reproducible; floating-point results can differ across hardware, dtype and library versions.

## Synthetic hindsight control

```sh
python -m promptwork controls --model /path/to/local/snapshot --device cuda --dtype float16 --run-dir results/controls-new
```

Twelve invented cases test whether explicit corrections reduce error-token
probabilities more than other tokens. The project-defined, pre-registered criterion
is lower correction localization than both same-topic and unrelated controls in
at least 10/12 cases for each comparison; it is not a literature criterion.
The `empty` follow-up measures the effect of the fixed hindsight block alone.
Each case also contains four complete three-exchange dialogue variants with a
shared correct final answer, for comparing the axes on the same synthetic inputs.

## Layout and work left

- `promptwork/gaussian/`: Gaussian posterior, weighting and segmentation.
- `promptwork/forward.py`: full-reference Forward interaction preparation.
- `promptwork/token_scoring.py`: shared token backend, limits, means and preflight.
- `promptwork/hindsight/`: token scoring, interactions and synthetic controls.
- `promptwork/loaders/`: schema, streaming reader, selection and pinned sources.
- `promptwork/models.py`: common offline model loading.
- `promptwork/pipeline.py`: selection, axis orchestration and run management.
- `promptwork/reporting.py`, `plotting.py`: outputs and analysis.
- `colab/combined.ipynb`: manual GPU run using the same CLI.
- `tests/`: one offline test suite; `examples/`: API demonstrations and an offline dialogue viewer.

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
