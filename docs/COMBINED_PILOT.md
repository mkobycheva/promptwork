# Reproducible joint pilot

The former combined.py is now `python -m promptwork score`. Models and formulas
are unchanged for subsequent user UIG values. Observer labels and diagnostics
have been removed, and the initial task has no UIG. Use the same prepared JSONL,
selection flags, snapshots and dtype
when comparing with an earlier run; source paths/timestamps/git metadata differ.
The final assistant candidate is a reference proxy, not factual ground truth.

Install `.[data,analysis,neural]` from the root pyproject. One-time model caching
is explicit; neither scoring nor summary commands download anything:

```sh
python -m promptwork prepare models --config configs/combined_pilot.json --download
python -m promptwork prepare models --config configs/combined_pilot.json --check-only
```

For the historical pinned pilot, the config contains input SHA-256 and exact model
revisions. CLI flags override its parameters, but cannot silently bypass its
checksum. Use it only with its matching input:

```sh
python -m promptwork score --axes information-gain,forward --config configs/combined_pilot.json --real --no-text --run-dir results/pilot-new
```

For another prepared input, pass its parameters directly. Example for cached
Qwen2.5-0.5B forward and the pinned Qwen3 embedding model:

```sh
python -m promptwork score --axes information-gain,forward,hindsight \
  --input data/wildchat/wildchat_english_7d6490e4_s0-7_f0.05.jsonl \
  --language English --limit 200 --select top --screen-top 20 --seed 42 \
  --real --device mps --dtype float32 --embed-batch-size 1 --no-text \
  --run-dir results/pilot-three-new
python -m promptwork summarize results/pilot-three-new
```

Use `--device cuda --dtype float16` on a T4. To reproduce Qwen3-4B runs, explicitly
set --model Qwen/Qwen3-4B and --model-revision
1cfa9a7208912126459214e8b04321603b3df60c. Models/dtypes are not directly comparable.
For the older first-200-line experiment, create that input window first; --limit
samples eligible conversations and never means a prefix. New validation studies
should use a planned random sample instead of Gaussian-top selection.

The pipeline scores Gaussian for every selected eligible conversation. The
all/random/top switch chooses forward-judged conversations. Hindsight scores only
those judged conversations and shares the already loaded forward; first user
turns have neither forward UIG nor hindsight. Category thresholds have been removed.

Outputs: common numeric-only turns.csv, combined_turns.csv and
screened_turns.csv, selected_hashes.txt, run_manifest.json, run.log, axes.png,
and with hindsight three_axes.png. Scatter plots have no automatic categories or
thresholds. selected_dialogues.jsonl retains private text; do not display or
publish it. The pipeline no longer exports review.jsonl, forward labels or
auxiliary forward diagnostics. Hindsight adds only hindsight_bits_per_token and
hindsight_abs_bits_per_token; null-control, token-count and truncation columns are removed.
The two scores retain their previous formulas and tokenization defaults. Special EOS is allowed in model metadata; no
decoded dataset tokens are exported.

```sh
python -m promptwork compare OLD_RUN NEW_RUN
python -m promptwork check-forward --device cpu
```

The first command reads CSVs only. The second loads a cached model and compares
cache-based scores to full forward, so run it manually. Float32 joint scoring
also has a preflight; low-precision runs explicitly skip that preflight.

Resume a completed matching run by repeating its score command with --resume.
Incomplete directories are preserved and require a new run directory. The
output-free colab/combined.ipynb invokes this CLI with the pinned Qwen3-4B,
embedding batch size 1 and the historical input-window/selection settings.
