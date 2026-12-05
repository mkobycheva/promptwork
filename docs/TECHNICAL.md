# PROMPTWORK technical guide

## Package and commands

All metric implementations are in `promptwork`. Forward Influence has been moved out
of the retired `demo-andrii/pwmeter` subproject into one `forward.py`. A single
`pyproject.toml` declares NumPy and the `dev`, `data`, `neural`, `analysis` extras;
the older `st` extra remains an embedding-only installation alias.

```text
promptwork/
  __init__.py             public Gaussian API
  __main__.py             command dispatcher
  gaussian/
    __init__.py
    core.py               Woodbury update and slow test oracle
    scoring.py            IGConfig and dialogue-level scoring
    segment.py            evidence segmentation
  forward.py             candidates, forwards, formulas and turn analysis
  hindsight/
    __init__.py
    interactions.py       x/y/o extraction, indices, null pairing
    scorer.py             fixed template, token preparation, backends, preflight
    metrics.py            advantage aggregates
    cli.py                internal standalone argument/output handling
    controls.py           invented positive control
    controls.json         twelve cases, unchanged
  loaders/
    __init__.py
    schema.py             common conversation representation
    reader.py             streaming JSONL reader
    selection.py          seeded per-language selection
    wildchat.py            pinned shards
    wildfeedback.py       annotation reconstruction
    wildfeedback_curated.py  paper's curated histories
    fixtures.py
    fixtures/scenarios.json
  embedders.py             embedding adapters and norm audit
  models.py                local snapshots and shared neural loader
  pipeline.py              file scoring, screening, axis joins, run lifecycle
  reporting.py             common CSV, manifests, summaries, regression comparison
  plotting.py              numeric two-axis and three-axis scatter figures
```

Examples `check_embedder.py` and `demo.py` illustrate the embedding/Gaussian API.
There is one test directory. Existing ignored datasets, results, baselines, caches
and reference ZIPs are local artifacts, not source to package or commit.

```sh
python -m promptwork --help
python -m promptwork prepare --help
python -m promptwork score --axes information-gain --help
python -m promptwork score --axes forward --help
python -m promptwork score --axes hindsight --help
python -m promptwork controls --help
python -m promptwork summarize --help
python -m promptwork compare --help
python -m promptwork check-forward --help
```

The dispatcher imports the requested command lazily. `hindsight/cli.py` contains
argument handling, not another implementation of the metric. Old examples/
compatibility wrappers, shell runners, separate summarizer scripts and the
standalone forward demo are retired. New scoring runs use the common CLI.

## Information Gain (Gaussian)

State is one covariance Sigma shared in dialogue order, with
Sigma_0 = sigma0_sq * I. Evidence chunk embeddings are z_i, anchor embedding q.
With an anchor, w_i = max(0, cos(q,z_i)) ** beta, then values below eta become zero.
Without an anchor weights are 1, bypassing the cutoff. alpha_i = w_i / sigma_sq;
only alpha_i > 0 enter an update. Define B = diag(sqrt(alpha)) Z:

```text
M = I + B Sigma B^T
IG = 0.5 * logdet(M)
Sigma' = Sigma - Sigma B^T solve(M, B Sigma)
```

The determinant sign must be positive; symmetrize Sigma' after the update. Empty
active evidence gives exactly zero gain. No d-by-d inverse or logdet per fast
update. ReferenceGaussianPosterior directly accumulates precision as a test
oracle. Both update APIs accept already-divided precision weights, not w.
Gains are nats; multiply by 1/ln(2) to obtain bits.

Defaults: sigma0_sq=1, sigma_sq=.25, beta=1, eta=.05, min_chunk_chars=12,
keep_short_turns=True, join_wrapped_lines=True, state_roles='both',
user_relevance='none'. No formula or default changed in the package migration.

`state_roles` controls whose evidence updates the posterior:

- `both`: user and assistant, conditional on the whole scored history.
- `user_only`: user evidence only; assistant text can still be a relevance anchor.
- `assistant_only`: assistant evidence only; users receive zero gain.

score_dialogue() returns DialogueScore(turns), with only index, role and information_gain_nats per
TurnScore. Input indices and supported roles are preserved; disabled and empty
turns have zero gain. Chunk counts, weights, cumulative gains, dialogue totals,
by_role() and user_share are no longer returned. Segmentation and relevance
weights still participate in exactly the same posterior update. Assistant
relevance always uses the last nonempty user message.
For enabled users, `user_relevance` is `none` (unit weights), `first_user`, or
`previous_assistant`. These user weights are experimental. Anchors are stripped,
nonempty full messages; ignored roles never become anchors. Texts are deduplicated
and embedded in one batch per dialogue. SentenceTransformerEmbedder emits L2-unit
vectors used in both cosine and posterior updates. Custom embedders' vectors are
used as supplied; only cosine calculation normalizes them.

Assistant-only plus keep_short_turns=False is the paper-style scoring mode.
The default retains short corrections, a deliberate deviation. First-turn gain
can be large under an isotropic prior. IG measures novelty relative to the scored
dialogue, not correctness or novelty relative to the LLM. Embeddings capture topic,
not negation: agreement and correction are not reliably separated by state mode.

Segmentation joins hard-wrapped prose, preserves paragraph/list boundaries,
recognizes punctuation, Latin/Cyrillic case and heuristic abbreviations. It is not
a grammatical parser. The length threshold and heuristics do not establish
comparability across languages/scripts. HashingEmbedder is deterministic signed
CRC32 feature hashing of lowercase word tokens, L2-normalized, zero on empty text;
it has no semantic validity.

## Forward Influence

The CLI axis is forward and its implementation is forward.py. This naming step
preserves the candidate-relative UIG formula. Its column is temporarily
forward_bits, not bits per token. Removing candidate softmax and moving averaging
to the token log-ratios is a separate subsequent change.

The forward scores candidate answers after each conversation prefix, then applies
softmax with the configured temperature. UIG = log2 P_after(z*) - log2 P_before(z*).
The public analyze() result is a DataFrame with only turn (1-based user count)
and forward_bits. The first user message defines the task and receives an empty UIG.
Subsequent user gains retain the existing formula and normalization. Only the two
prefixes around each scored user message are evaluated; assistant-after-user
prefixes and their former diagnostics are no longer scored or exported.
Automatic labels, category thresholds, entropy/KL/JS, repetition and
repair/corruption outputs have been removed from the API and pipeline.

There is one candidate builder: distinct nonempty assistant-answer prefixes,
default 300 characters. z* indexes the actual last nonempty assistant answer,
including when it repeats an earlier candidate (A,B,A -> reference A). Fixtures
use their explicit candidates/gold reference. A final logged reply is a proxy,
not independent factual ground truth. Conversations without two candidates are
ineligible for forward scoring.

HFForwardScorer uses the chat template with enable_thinking=False (TypeError fallback),
a final probe, add_special_tokens=False and left truncation (default 3000 tokens).
It caches the prompt, scores candidate tokens, and restores the cache by a negative
removal count. Candidate log-probs use sum or mean normalization; the pipeline
retains mean by default. Model weights use the requested dtype; logits are cast
to float32 before log-softmax. Float32 preflight checks a full-forward oracle and
candidate-order independence; other dtypes explicitly skip that check. Non-finite
scores abort with the conversation id, without quoting dataset text.

KeywordForwardScorer is an offline test double, not a neural substitute.

## Hindsight Influence

For logged response y and user follow-up o, with preceding history x:

```text
A_j = log p_theta(y_j | x, hindsight(o), y_<j)
    - log p_theta(y_j | x, y_<j)
```

The model is frozen; no generation, sampling or training occurs in scoring. Values
are nats, with named _bits aggregates divided by ln(2). These scores are not KL
estimates. Natural logged responses are off-policy and often written by another
model; synthetic controls use hand-written responses. The axis measures how the
follow-up changes one measuring model's view of a particular previous answer,
not factual novelty, correctness or provider value.

Extract adjacent assistant/user pairs. Remove empty history messages, take the
last K=5 messages, drop leading assistants, require a valid alternating history
starting and ending with user; skip empty y or invalid history. msg_index is the
0-based original follow-up message index; user_turn_no is its 1-based user count.
The first user and an assistant without follow-up have no hindsight value.

The fixed neutral HINDSIGHT_TEMPLATE is unchanged. It is appended as an assistant
message before the generation prompt, using enable_thinking=False with fallback.
Response text is rstrip() plus EOS, tokenized separately without extra specials.
Base and hindsight response IDs must match exactly. Prompt cap 2048 uses left
truncation; response cap 512 keeps the prefix and can remove appended EOS. There
is no ignore_first_k. Log-probs include every retained response token.

Backend logits are restricted to response prediction positions, with float32
log-softmax and explicit mask-derived position_ids. Standalone batches default to
4; joint scoring uses 1. Preflight compares batched and individual scores at
rtol=atol=1e-4 and records success/failure plus max difference in the manifest.
The metric API returns only mean_A and mean_abs_A, plus their _bits conversions:

```text
mean_A     = mean_j(A_j)
mean_abs_A = mean_j(abs(A_j))
```

Signed mean_A preserves direction; mean_abs_A retains the magnitude of opposing
token effects. Both average over all retained response tokens, including EOS when
it is retained. The formulas, template and tokenization defaults are unchanged.
score_interactions() returns a list of interaction keys and these four values;
it no longer returns per-token arrays or auxiliary diagnostics. Tokenization
counters remain internal to preparation while the length-policy refactor is pending.

Null follow-ups, specificity, sum/threshold/NLL aggregates, the tau parameter and
--dump-advantages have been removed from API, CLI and outputs. There are only two
passes per interaction: base and actual follow-up. The common summarize command
reports means/medians of the retained axis scores and preflight status. The
separate hindsight report, bootstrap and length/NLL diagnostics are removed.

Reference: Kleine Buening et al., arXiv:2603.12273. We measure rather than train,
and use a 512-token response cap. The earlier unrelated-follow-up null control
is no longer part of the tool.
The authors' visualization script uses a different, more directive user-block
prompt; our neutral assistant-message variant matches their Qwen3-4B offline
collator. Numerical agreement and validity of our aggregate metrics need separate
checks. The pre-registered synthetic control has not established validity.

## Data schema and selection

In memory: {id, source, language, turns, meta?}. Turns have lowercase user/assistant
roles, content and optional raw labels. Disk JSONL uses conversation_hash instead
of id, preserving compatibility with prepared files. Sources: wildchat,
wildfeedback, wildfeedback-curated, fixture. Reader errors name file and line.

Selection streams metadata, applies filters, sorts eligible candidates by full id,
then samples with random.Random(f'{seed}:{language}').sample. A second pass reads
selected records. `all` language selection chooses the top K labels; explicit
labels are case-insensitive. Source selection is language-agnostic, while metrics
retain their language limitations. Identical ids/selection parameters reproduce
the chosen set; numeric values depend on model/dtype/hardware/library versions.

Gaussian-only keeps seven configs: both/user_only x none/first_user/
previous_assistant, plus assistant_only with keep_short_turns=False. Defaults:
25 per language, top 5 languages, seed 42, 4–20 messages. Standalone hindsight uses
the same base selection defaults. Joint/forward runs preserve candidate-eligible
selection, limit=200, seed=0, select=random, screen_top=20; fixtures judge all four
candidate scenarios. Joint runs use one IGConfig, default both/none. Explicitly
record flags when comparing runs: identical CLI names do not remove eligibility
or legacy default differences across standalone paths.

With Gaussian+forward, Gaussian scores every selected conversation. all/random/top
chooses forward-judged conversations; top ranks the sum of user information_gain_bits excluding
the first user. Hindsight runs only on those judged conversations, sharing the
forward's exact loaded model/tokenizer. Gaussian+hindsight without forward scores
the selected set directly, without candidate eligibility or forward screening.
To compare all three axes on the same turns, use a joint run.

Pinned preparation:

- WildChat source commit 7d6490e462285cf85d91eabea0f9a954fbddcd1f, default shards 0,7.
  Exact selected shard filenames only, sizes printed, approval unless --yes;
  all shards require --shards all. Case-insensitive language filter, message
  limits, deterministic SHA256 salt+hash sampling, SQLite sort, JSONL and manifest.
- WildFeedback annotation source commit 8b1a3e530b949d6aacfad6ba8912e209a05bc846,
  converted parquet 33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc. Reconstruct across row
  groups using UtterranceId, validate roles/indices, count full reconstructed
  conversations. Raw labels are metadata, never scoring/filter inputs; Summary
  is dropped. Language is English. No attempted WildChat hash linking.
- WildFeedback-curated reads only conversations from wildfeedback/train/0000.parquet
  at converted commit 33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc; never chosen/rejected.
  Clean human/gpt roles; filter <3 messages, >100000 total characters, any assistant
  >4096 characters, and no valid hindsight interaction. Content hashes identify
  conversations. This is the paper's subset; annotation reconstruction is not.

Manifests record pinned inputs, hashes, parameters, counts and versions. Preparation
is idempotent; curated preparation refuses overwrite without --force. Existing
prepared file bytes/checksums are unchanged by the package reorganization.

## Models, outputs and reproducibility

models.py owns pinned cache lookup, local-only language model loading, device,
dtype, seed and embedding preparation. Neural imports are lazy. Language models
load in eval mode; all scoring uses no_grad. Embeddings stay float32, L2-normalized,
batch size 32 by default (--embed-batch-size 1 for small GPUs). Joint forward dtype
is float32 by default, auto device CUDA then MPS then CPU. Standalone hindsight
retains its MPS/CPU default and float32; explicit CUDA/dtype are supported.
Model caching is manual: prepare models --config CONFIG --download enables it;
without --download that command only checks cache. Scoring never downloads models.

CLI axes are information-gain, forward and hindsight. Model flags are --model
and --model-revision (shared by the two model-based axes); embedding flags remain
--embed-model and --embed-revision. Old axis identifiers and model flag names are
not aliases. The model snapshots and numerical defaults have not changed.

All scoring commands write numeric-only turns.csv with conversation_id, source,
language, msg_index, user_turn_no, config and axis columns. Common columns include
information_gain_bits, forward_bits, hindsight_bits_per_token and hindsight_abs_bits_per_token; unavailable axes/turns
have empty fields. Neither Gaussian nor hindsight adds diagnostic score columns.
Keys include config for the Gaussian-only comparison grid, which retains its seven
configurations. Gaussian canonical gains use unrounded values. The Gaussian-only
stdout summary reports mean/median user-turn information_gain_bits per language and config,
without dialogue totals, user_share, cumulative gain or relevance-filter counts.

Gaussian-only scoring writes turns.csv, selected_hashes.txt and run_manifest.json
(plus run.log through the CLI). The former wildchat_scores.csv and
wildchat_turns.csv exports have been removed. Joint combined_turns.csv,
screened_turns.csv and standalone hindsight_interactions.csv remain during
output cleanup.
Joint figures are plain numeric scatter plots: axes.png replaces quadrants.png,
and three_axes.png compares Gaussian/UIG/hindsight without labels, category colours
or thresholds. Signed UIG has a zero line. First user turns have Gaussian only
and do not enter pairwise plots when the other score is missing. The pipeline no
longer writes review.jsonl or candidate-state exports. Existing selected-dialogue
JSONL contains text; keep it private. Joint stdout and score CSVs are numeric-only;
the --no-text flag remains for other paths. The manifest may store a special EOS
string, not dataset tokens.

Runs have manifests, time and logs; use --resume to skip a completed matching run.
A parameter or input-hash change refuses resume. Incomplete outputs are preserved:
use a new directory. Hindsight/controls retain explicit --force where supported.
The shared summarize command reads existing numeric files; no neural model load.
Differences in timestamps, file paths, git/source metadata and added canonical
files are expected after refactoring. Observer diagnostic columns, its first-turn
score and label-based figures are intentionally removed; subsequent user UIG
values retain their existing definition.

```sh
python -m promptwork compare OLD_RUN NEW_RUN
python -m promptwork check-forward --device cpu
```

Comparison checks combined information_gain_bits/forward_bits within absolute 1e-4,
including matching missing values. Both runs must use the current column names;
historical CSVs and manifests are left unchanged by the rename. It does not compare removed labels.
Cache checking is a manual neural diagnostic, not part of routine toy execution.
No real models were run during the refactor. The Colab notebook keeps the earlier
200-line prepared input windows, then --limit 200 --select top --screen-top 20
--seed 42 --language English; limit itself is a random eligible sample size.
It uses --embed-batch-size 1 rather than rewriting source, and the pinned Qwen3-4B
snapshot. Upload a freshly archived committed source ZIP plus prepared JSONL files.

## Synthetic controls

Twelve invented English cases each have exactly one marked error and four stored
follow-ups. The run adds empty as a fifth type without changing controls.json.
Fast-tokenizer offsets map error_text to retained tokens; failed/ambiguous mappings
are skipped with reasons. Overall metrics include EOS; localization groups exclude
it. Localization = mean_A_error_tokens - mean_A_other_tokens. The project-defined
pre-registered criterion (not from literature) requires lower correction localization
against both same_topic and unrelated in >=10/12 cases each, with all 12 scored.

```sh
python -m promptwork controls --model /path/to/snapshot --device cuda --dtype float16 --run-dir results/controls-new
```

The empty follow-up measures the effect of the fixed block alone.
The detailed token exports and exploratory analyzer have been removed. The twelve
cases retain four complete three-exchange dialogue variants each (48 dialogues),
with a shared correct final answer within each case. These support comparison of
the axes on identical synthetic conversations. The original control summary and
its fixed criterion remain available during the scoring refactor.

## Tests and work left

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

All tests are in tests/, including forward UIG and output-schema checks. Tests use
random arrays, synthetic parquet, fixtures, fake backends and locally initialized
tiny models; no pretrained weights or network downloads. Cached-tokenizer checks
skip if unavailable. Core checks cover Woodbury/reference agreement, monotonicity,
telescoping and zero updates; orchestration checks cover privacy, selection,
all axis subsets, dtype/batch plumbing, cache restoration, common keys and resume.

Completed: one CLI, forward migration, one candidate builder, one pyproject,
shared model loading, retirement of wrappers/runners, common turn export and
summaries. Old internal import paths moved; the public top-level Gaussian API stays.

Work left:

- Replace Qwen3-Embedding-0.6B for the Gaussian axis in a separate future
  experiment. Select and validate a dedicated replacement embedder; retain the
  current Qwen embedder during the Forward/Hindsight unification and Llama pilot.
- Assemble separately labelled development and held-out test sets from natural
  conversations, synthetic variants and consenting private conversations.
- Complete numerical comparison with authors' scorer under matching inputs/dtype,
  diagnose template effects and positive-control failure before validity claims.
- Specify expected behaviour for each axis; avoid Gaussian-top selection for an
  unbiased validation set and keep variants of one conversation in one split.
- Add independently verified references/candidate handling for research datasets;
  final-answer proxies and automatically produced labels are not truth labels.
- Validate language/script and length/truncation effects, numerical stability on
  long dialogues, and model/dtype dependence with manual neural runs.
- Further reduce orchestration size only if usage justifies it; do not merge the
  three metric implementations into a monolithic formula file.
