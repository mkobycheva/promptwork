# Reproducible joint pilot

The joint command is python -m promptwork score. Forward now measures mean token
log-ratios on the explicit reference_answer in the input JSONL, without candidate softmax. Its numbers
are intentionally different from historical UIG. Hindsight keeps its formula and
fixed template, with the shared full-response skip policy. Existing results stay
unchanged on disk. Missing references skip Forward; the last reply is not used
as a fallback. Reference answers are experimental targets, not verified truth.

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

The pipeline scores Gaussian for every selected conversation. all/random/top
chooses a shared pool for Forward and Hindsight. Language/message filters replace
the old candidate eligibility rule, so hashes can differ from previous runs.
K=5 is fixed before rendering the pair; both prompts and the complete response
must fit 2048/512 tokens and the model context limit. Oversized inputs get empty
scores and an explicit skip reason. No independent context or answer truncation.

Outputs: turns.csv (five scores plus turn keys and two skip reasons),
selected_hashes.txt, run_manifest.json, run.log, axes.png and three_axes.png.
selected_dialogues.jsonl retains private text; do not display or publish it.
The figure compares signed means; absolute means are retained in the CSV.
There is no combined_turns.csv, screened_turns.csv or candidate-state export.

```sh
python -m promptwork compare OLD_RUN NEW_RUN
```

Compare only runs using the same current method/schema. Float32 joint runs perform
the shared token scorer preflight automatically; use --preflight to request it for
other dtypes. No model is loaded by summarize or compare.

The summarize command creates report.html: a local private dialogue viewer with
per-turn scores, dialogue sums/coverage and a labelled interactive 3D plot. Open
it directly in a browser. Existing SUMMARY.md files are left unchanged.

Resume a completed matching run with --resume. Incomplete directories require a
new run directory. Local notebooks should use turns.csv as their completion
marker, rather than combined_turns.csv. The local notebook and dialogue viewer
are not edited by this implementation step; their legacy candidate-eligibility
indicator is no longer the pipeline's eligibility rule.

For the fixed synthetic pilot, use the same score command with
--input data/synthetic_dialogues.jsonl --language English --limit 48 --select all.
Use --toy for an offline smoke test or --real with cached snapshots for neural
scores. There is no separate controls command, loader or result format.
