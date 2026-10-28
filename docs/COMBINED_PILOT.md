# Combined pilot: local input, pinned models, reproducible sample

[Project overview](../README.md) · [Technical reference](TECHNICAL.md)

## Status and scope

The files prepare the experiment; they do not establish metric validity.
Neural results require a separate, explicitly launched local run and review.
The obsolete Colab notebook and bundle exporter have been removed.
The older Gaussian-only WildChat run is preserved under
`results/20261010T135528933625Z/`: 10 English conversations, seven IG configs,
Qwen3-Embedding. The new combined pilot is a separate experiment.

The pilot uses existing prepared data, not another WildChat download. Do not
run `prepare_wildchat.py` again for this pilot. Legacy runners have not been
removed: first validate this replacement before deleting working baselines.

## Fixed experiment

[configs/combined_pilot.json](../configs/combined_pilot.json) records:

| Parameter | Value |
| --- | --- |
| Data | Existing shard-0 JSONL, 1,409 conversations; pinned input SHA-256 |
| Language | English, explicitly chosen for this pilot; no language-specific algorithm |
| Initial sample | 10 eligible conversations, sorted full hash then `Random("42:English").sample` |
| Eligibility | 4–20 original messages, user evidence, >=2 distinct answer prefixes |
| Observer selection | `all` for pilot; `random`, 2 of the same 10, for smoke test |
| Embedder | Qwen/Qwen3-Embedding-0.6B @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Observer | Qwen/Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775` |
| Precision | float32 model weights; float64 Gaussian calculation |
| IG | Explicit config, `both`, `user_relevance=none`, default numerical settings |
| Embedding | L2-normalized, no query/document instruction prefixes, 512-token cap |
| Observer | `length_norm=mean` in BOTH scenarios and JSONL, temperature 1, 3000 context tokens |
| Candidates | Distinct first 300 characters of assistant answers; actual final reply maps back to its candidate index |
| sem_low | Exact selected-sample median, excluding the first user turn per conversation; recorded before judging |
| UIG threshold | ±0.5, an uncalibrated heuristic |

The full file is scanned before sampling; `--limit` now means sample size, not
first-N input rows. The same shared sampling rule is used by the Gaussian-only
runner. Candidate eligibility is an extra combined requirement, so its candidate
pool may differ. Full hashes are retained. One explicit language per combined
run avoids pooled language summaries and thresholds. Other languages can use
another config/override; the existing input contains no Ukrainian sample.

The median is temporary, not a scientific calibration. It is computed from all
10 selected dialogues even when only two are judged. Both modes therefore share
semantic scores and threshold. Use `--sem-low` to provide a separately calibrated
fixed threshold later; do not copy one from toy embeddings.

`mean` produces length-normalized scores, softmax-normalized over the supplied
candidates. `UIG_bits` is the log2 ratio of that induced candidate probability.
It is not the log-likelihood change of a full answer. `sum` is available explicitly
for sensitivity experiments, with all other settings held fixed.

**WildChat's final answer is a proxy, not verified truth.** Automatic REPAIR and
CORRUPTION describe movement relative to that reference. The target lookup fixes
the A→B→A case: target A, not the last *distinct* candidate B. These changes are
in combined orchestration; portable cache restoration is implemented in HFObserver.

## Local execution

From the repository root, using the existing virtual environment:

```sh
.venv/bin/python -m pip install -r demo-andrii/requirements-combined.txt
.venv/bin/python -m pip install -e .

# Online once: downloads only pinned model files, NOT dataset shards.
.venv/bin/python examples/prepare_combined_models.py --config configs/combined_pilot.json

# Optional offline snapshot check:
.venv/bin/python examples/prepare_combined_models.py --config configs/combined_pilot.json --check-only

# Two-dialogue smoke test from the fixed sample of 10:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python demo-andrii/combined.py \
  --config configs/combined_pilot.json --real --select random --screen-top 2

# Full pilot: judge every one of the same 10 sampled dialogues.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python demo-andrii/combined.py \
  --config configs/combined_pilot.json --real --select all
```

A new UTC run directory is created for every command. `--run-dir` can set an
explicit NEW directory. CLI flags override config fields. Relative JSONL paths
are relative to the repository root; config path is relative to the shell cwd.
Changing input requires updating its pinned checksum in a copied config.

Without `--real` the same commands test orchestration with toy models only.
Without config/JSONL, `python demo-andrii/combined.py` runs all four scenarios.
Scenario mode ignores observer selection; normalization mode remains explicitly
`mean` when real models are used. No pretrained model is loaded by a toy run.

## Preflight and outputs

Before semantic scoring, the runner verifies the source input checksum against
the config and, when present, the preparation manifest. Real runs resolve both
pinned snapshots with `local_files_only=True`, using the same file patterns as
model preparation: JSON, safetensors, text/tokenizer files. Model cards and Git
metadata are intentionally omitted and not required by the offline completeness
check. Missing requested model files still cause an error.
The offline path never silently switches models or revisions. HFObserver
restores the KV cache with `crop(-tokens_added)`, supporting both older and
negative-count-only APIs. Combined uses HFObserver directly; its preflight remains.

Real observer preflight compares cached scoring with a short full-forward
reference at rtol/atol 1e-4, and checks candidate-order invariance. It stops on
failure. This validates the scoring implementation for a short example, not
semantic quality. Each run records output norms and embedding inputs above the token cap.
The removed wrapper no longer exports `observer_scores_after_prefix` in
review.jsonl or `observer_truncation` (prefixes, prefixes_over_limit,
max_untruncated_length) in run_manifest.json. Probability states and CSV columns
are unchanged.

```text
results/combined/<UTC timestamp>/
  selected_hashes.txt        # Complete sample, including unjudged conversations
  selected_dialogues.jsonl   # Full texts for review/reproduction
  screened_turns.csv        # sem_bits for every selected user turn, judged flag
  combined_turns.csv        # Judged turns; exact 10-column combined schema
  review.jsonl              # Candidate targets, prefix distributions and real-model scores
  quadrants.png
  run_manifest.json
  run.log
  error.txt                 # Only after failure
```

The combined CSV columns remain conversation, language, turn, user_text, sem_bits,
UIG_bits, TWR, outcome, label, combined_label. `label` and `combined_label` are
separate. `--no-text` hides CSV/printed user_text only: selected JSONL and review
candidates still contain source text.

The manifest records status, input/preparation checksums, source-file checksums,
Git commit/dirty flag where available, versions, device/dtype, model revisions,
IGConfig, exact threshold, probe/chat-template hash, preflight, selected/judged/
completed hashes, embedding norm/truncation statistics and artifact checksums.
Source checksums preserve provenance even without a `.git` directory.
Versions are recorded rather than fully locked; numeric outputs can differ
across hardware/library versions. Model revisions and dialogue selection are fixed.

CSV/review and manifest checkpoints are updated after each judged dialogue.
There is no automatic resume; partial results are explicitly identifiable by
status/completed hashes. Do not compare partial runs as complete experiments.

## Manual review and next steps

For several turns with positive/negative UIG, repetition, and high sem_bits but
small UIG, inspect the original dialogue, candidate list, target, and before/
after distributions. Check truncation and whether the reference is sensible.
Use this to find implementation/data problems, not to calibrate thresholds on
an arbitrarily favourable example.

Once the pilot works, compare sum/mean or stronger observers on the **same**
selected hashes. The duplicate observer and obsolete Colab workflow are now
removed. Public compatibility wrappers and active local tooling remain.
The unused calibration helpers, their scikit-learn dependency, and the unused
judge prompt stub have been removed.

## Cleanup regression check

Offline checks: **86 tests at the repository root**, **7 in demo-andrii/**.
The portable cache restore is now in HFObserver; preflight remains enabled.
The removed audit wrapper's raw score history and observer truncation statistics
are intentionally absent. This does not remove any CSV column or probability
state, and is not intended to change sem_bits, UIG_bits or combined_label.

The following commands are prepared for manual execution, not run during cleanup.
Run from the repository root in a normal Mac terminal for MPS access:

```sh
ONLY=wildchat_combined PYTHON=.venv/bin/python DEVICE=mps DOWNLOAD_MODELS=0 \
  bash scripts/run_real.sh results/real_runs/cleanup2-wildchat-combined
```

This reads the same prepared WildChat input, preserves its first-200 window,
and judges the top 20 eligible conversations. It uses seed 42, pinned Qwen3
embeddings and Qwen2.5 observer, mean normalization and --no-text. Do not use an
old completed output directory: resumption would skip that run. Set a different
new path if the example path already exists. No model download is requested.

After it finishes:

```sh
.venv/bin/python scripts/compare_combined_runs.py \
  results/real_runs/20261028T190237Z/wildchat_combined \
  results/real_runs/cleanup2-wildchat-combined/wildchat_combined
```

The comparator matches `(conversation, turn)`, requires identical combined_label,
and checks absolute differences in sem_bits and UIG_bits <=1e-4 (no relative
tolerance). It reports aggregate counts only, never row texts. Missing or extra
keys, duplicate keys and non-finite values fail the check. Exit 0 means MATCH,
1 means differences, 2 means invalid/missing input. It has been prepared, not run.

To produce/update a text-free run summary manually:

```sh
python scripts/summarize_real.py results/real_runs/cleanup2-wildchat-combined
```

The local model downloader, fixed config and requirements-combined.txt are
retained because they support this local workflow independently of Colab.
