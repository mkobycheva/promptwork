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
  forward.py              final-reference interaction extraction and prompts
  token_scoring.py         shared token backend, paired scoring, limits and preflight
  hindsight.py            fixed template, interaction extraction and contexts
  interactions.py         shared interaction record and K-message history window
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
data/synthetic_dialogues.jsonl  48 invented dialogues in standard input format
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
python -m promptwork summarize --help
python -m promptwork compare --help
```

The dispatcher imports the requested command lazily. Forward and Hindsight each
have one module and use the same score CLI in pipeline.py, shared interactions
and token backend. There is no separate hindsight parser, sampler or CSV exporter.
Old examples/ wrappers, shell runners and standalone axis demos are retired.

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

For a user follow-up o, let H be the fixed history before it, including the
preceding assistant reply. R is the full last nonempty assistant reply in the
conversation. Both passes append the unchanged final-answer probe:
"Based only on the conversation above, what is the correct final answer? Reply
with the answer only." The probe is context, not a candidate list.

```text
A_forward,j = log p_theta(R_j | H, o, probe, R_<j)
            - log p_theta(R_j | H, probe, R_<j)
forward_bits_per_token     = mean_j(A_forward,j) / ln(2)
forward_abs_bits_per_token = mean_j(abs(A_forward,j)) / ln(2)
```

There are no alternative candidates, candidate softmax, temperature, 300-character
prefix cap, or sum/mean switch. Vocabulary log-softmax is still required to read
individual token probabilities. Averaging happens after the per-token difference.
The full reference is used even when the final reply repeats an earlier reply;
fixtures use the same reference rule, not their legacy candidates/correct fields.
A logged final reply is a proxy, not verified correctness or a task specification.
It can be incomplete, answer a different sub-question, or already appear in the
history for a trailing user follow-up. A task-summary target is a future experiment.

The first user turn has no Forward value. Subsequent turns use the original
message index and 1-based user-turn count. Forward history ends with an assistant;
Hindsight history ends with the user prompt before that assistant's response.
Both axes reuse history_window and the token scorer described below.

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
The response is tokenized once and the identical IDs are supplied to both passes.
There is no ignore_first_k. Log-probs include every response token and appended EOS.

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
token effects. Both average over the complete response including EOS. The arithmetic and fixed
hindsight template are unchanged. score_interactions() returns interaction keys,
these four values (or None) and skip_reason; no per-token arrays are exported.

### Shared token scorer and length policy

Both directions use token_scoring.py: one lazy HFBackend, one loaded model and
tokenizer, one response-only logit implementation and the same two aggregates.
K=5 is chosen once per interaction, after removing empty history messages and
before adding the follow-up or hindsight block. Drop leading assistants and
require alternating history starting with a user. Neither pass is shortened again.
Forward and Hindsight naturally end their histories at different message indices.

Defaults are max_prompt_tokens=2048 and max_response_tokens=512, with append_eos=True
in both CLIs. Limits include rendered chat-template tokens and EOS. If either
prompt is too long, the full response is too long, or prompt plus response exceeds
the declared model/tokenizer context capacity, skip the pair. No response prefix
or independent left-truncated context is scored. The five numeric score columns
are accompanied only by forward_skip_reason and hindsight_skip_reason. Reasons:
initial_user_turn, not_selected, no_reference, invalid_history, empty_response,
empty_prompt, prompt_limit, response_limit or model_context_limit. These are
operational explanations, not annotation labels or extra metrics.

Low-level response_ids supports the existing manual diagnostic's EOS argument;
the two scoring CLIs always append EOS. Float32 joint runs automatically perform
the shared batched-versus-single preflight; --preflight explicitly requests it in
other modes. Failures stop the run. Non-finite token log-probabilities abort and
identify the conversation. The old cache-based scorer and check-forward command
are removed; scripts/scorer_sanity.py remains a manual neural diagnostic.

Null follow-ups, specificity, sum/threshold/NLL aggregates, the tau parameter and
--dump-advantages have been removed from API, CLI and outputs. There are only two
passes per interaction: base and actual follow-up. The common summarize command
writes a local HTML report of dialogue text, turn scores, sums and preflight status. The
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
25 per language, top 5 languages, seed 42, 4–20 messages. All runs that include
Forward or Hindsight now share defaults limit=200, seed=0,
select=random, screen_top=20; toy fixtures use all seven packaged conversations.
All model axes use language/message eligibility and the shared sorted-hash seeded
sampler, without a candidate eligibility filter. This can change selected hashes
relative to older candidate-based runs even with the same seed.

Gaussian scores all selected conversations. all/random/top then chooses the pool
for both Forward and Hindsight; top uses summed non-first user Information Gain.
One turns.csv contains every selected user turn. Model scores outside the evaluated
pool stay empty with not_selected. Both model axes share the same model and pool;
missing valid histories or oversized targets can still cause per-axis skips.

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
is float32 by default, auto device CUDA then MPS then CPU. Hindsight-only uses
the same model-loading path and defaults.
Model caching is manual: prepare models --config CONFIG --download enables it;
without --download that command only checks cache. Scoring never downloads models.

CLI axes are information-gain, forward and hindsight. Model flags are --model
and --model-revision (shared by the two model-based axes); embedding flags remain
--embed-model and --embed-revision. Old axis identifiers and model flag names are
not aliases. Model snapshots, formulas and token limits are unchanged. Hindsight-only
selection/device defaults now match the common pipeline; use explicit flags for
planned experiments rather than relying on the retired standalone defaults.

All scoring commands write numeric-only turns.csv with conversation_id, source,
language, msg_index, user_turn_no, config and axis columns. Common columns include
information_gain_bits, forward_bits_per_token, forward_abs_bits_per_token,
hindsight_bits_per_token and hindsight_abs_bits_per_token; unavailable axes/turns
have empty fields. Neither Gaussian nor hindsight adds diagnostic score columns.
Keys include config for the Gaussian-only comparison grid, which retains its seven
configurations. Gaussian canonical gains use unrounded values. The Gaussian-only
stdout summary reports mean/median user-turn information_gain_bits per language and config,
without dialogue totals, user_share, cumulative gain or relevance-filter counts.

Scoring writes one numeric turns.csv, selected_hashes.txt, run_manifest.json and
run.log. Joint runs retain private selected_dialogues.jsonl for replay. There is
no combined_turns.csv, screened_turns.csv, review.jsonl or standalone
hindsight_interactions.csv. Every axis subset uses turns.csv. Figures axes.png and three_axes.png show
signed means, without rule labels or thresholds, with zero lines on signed axes.
Mean absolute scores are available alongside signed scores in turns.csv. Keep
selected-dialogue files private; logs and score tables never contain dialogue text.

Runs have manifests, time and logs; use --resume to skip a completed matching run.
A parameter or input-hash change refuses resume. Incomplete outputs are preserved:
use a new directory. The former hindsight --force option is removed; use a new directory or a matching
--resume.
The shared summarize command writes report.html from existing results, with no
neural model load. Its output is intentionally text-bearing and private; stdout
remains text-free. Existing SUMMARY.md files are preserved and no new Markdown
summary is generated.

The standalone HTML embeds its data and uses Canvas for a rotatable/zoomable 3D
plot with labelled dialogue points; it makes no network requests. Separate run/config groups are labelled individually, without pooling their scores. Click a point or list
entry to show the complete conversation and five scores on each user message.
Raw source labels remain available in a collapsed section.

Dialogue coordinates are sums over available user-turn scores, including initial
Gaussian IG. The plot uses absolute model scores with scales starting at zero.
Summing per-turn mean token log-ratios is an unweighted descriptive aggregate,
not a joint log-ratio, KL or a length-independent measure. Coverage excludes the
initial task for model axes. Missing values stay unavailable; partial totals have
hollow markers, and groups missing a coordinate are listed but not plotted.
Text is rendered with textContent, the embedded JSON escapes HTML delimiters, and
CSP blocks network access. Original-input metadata is recovered only when its
checksum matches and the saved message texts agree. No score files are modified.
Differences in timestamps, file paths, git/source metadata and added canonical
files are expected after refactoring. Diagnostic columns, first-turn model scores
and label-based figures are removed. Forward intentionally changes its formula;
Hindsight values are unchanged for complete, in-limit inputs. Oversized inputs
now skip rather than contribute truncated-response scores.

```sh
python -m promptwork compare OLD_RUN NEW_RUN
```

Comparison checks all five scores in turns.csv within absolute 1e-4, including
matching missing values. Keys are conversation_id, msg_index and config. Both runs
must use the same current schema and method; old candidate-relative UIG is not
comparable with the new Forward scores. Historical files are left unchanged.
Neural scoring diagnostics are manual, not part of routine toy execution.
No real models were run during the refactor. The Colab notebook keeps the earlier
200-line prepared input windows, then --limit 200 --select top --screen-top 20
--seed 42 --language English; limit itself is a random eligible sample size.
It uses --embed-batch-size 1 rather than rewriting source, and the pinned Qwen3-4B
snapshot. Upload a freshly archived committed source ZIP plus prepared JSONL files.

## Synthetic JSONL dataset

data/synthetic_dialogues.jsonl is a normal on-disk conversation dataset,
using conversation_hash, source=fixture, language=English and turns. It contains
48 six-message conversations: 12 cases x four follow-up types. meta retains
scenario_id, followup_type, error_text and the existing reference-policy metadata.
All message texts and ids are preserved from the previous embedded controls.
No custom loader or controls command exists: use the ordinary reader and pipeline.

```sh
python -m promptwork score --axes information-gain,forward,hindsight \
  --input data/synthetic_dialogues.jsonl --language English \
  --limit 48 --select all --seed 42 --toy --run-dir results/synthetic-toy
```

For neural scoring replace --toy with --real and supply the same cached model,
device, dtype and embedding arguments as for a real JSONL. --limit 48 selects all
variants; --select all evaluates all selected conversations with both model axes.
The seed fixes their order. Standard file checksums, --resume, manifests, outputs
and figures apply. The dataset is tracked source data rather than package runtime
code; git archive includes it. .gitignore allows this single tracked file in data/
and continues to ignore every other local dataset. No dataset is stored inside
the axis implementations.

Expect 144 user rows: the first turn has only Information Gain, subsequent turns
have both influence directions when they fit the limits. Compare the four types
within each scenario; their common final answer is scripted, not evidence that
unrelated/thanks messages cause a real correction. The old token-localization
runner, offset mapping, empty control and criterion report are retired. Historical
results remain unchanged; the new experiment does not reuse the old criterion.

## Tests and work left

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

All tests are in tests/, including signed token-ratio and output-schema checks. Tests use
random arrays, synthetic parquet, fixtures and fake backends; no model execution,
pretrained weights or network downloads. Cached-tokenizer checks
skip if unavailable. Core checks cover Woodbury/reference agreement, monotonicity,
telescoping and zero updates; orchestration checks cover privacy, selection,
all axis subsets, dtype/batch plumbing, fixed context windows, complete-response
skips, common keys and resume.

Completed: one CLI, shared token scorer for Forward/Hindsight, removal of candidate
builders and cache-scoring duplication, one pyproject,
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
- Add independently verified reference targets or a task-summary target for research datasets;
  final-answer proxies and automatically produced labels are not truth labels.
- Validate language/script and length/truncation effects, numerical stability on
  long dialogues, and model/dtype dependence with manual neural runs.
- Further reduce orchestration size only if usage justifies it; do not merge the
  three metric implementations into a monolithic formula file.
