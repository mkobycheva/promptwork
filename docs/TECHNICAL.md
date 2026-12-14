# PROMPTWORK technical guide

This guide describes the current toolkit. It measures properties of user
messages in a logged dialogue; it does not update model weights or establish
whether a message is correct or valuable. `README.md` gives the commands for
scoring your own JSONL and for using the pinned paper configuration with the
separately released evaluation dataset.

## Package and data flow

```text
JSONL -> reader/selection -> Gaussian IG + Forward + Hindsight
      -> turns.csv + run_manifest.json + selected_dialogues.jsonl
      -> summarize -> report.html
```

The implementations are in `promptwork/gaussian/`, `forward.py`, and
`hindsight.py`. The two influence axes share `interactions.py` for history
selection and `token_scoring.py` for model log-probabilities. `pipeline.py`
selects dialogues and joins results by user-message index. `reporting.py` and
`report_template.html` build the offline report. `loaders/reader.py` and
`loaders/schema.py` validate input JSONL; dataset-specific preparation commands
are optional and are not required to score an existing JSONL file.

The package includes seven small fictional fixtures for offline toy execution.
There is no bundled evaluation corpus. The `data/`, `results/`, and `archive/`
directories are local and ignored by Git.

## Input and selection

Each JSONL record has a unique `conversation_hash`, a `language`, and a `turns`
list. Every turn has `role` (`user` or `assistant`) and string `content`. A
nonempty `reference_answer` is optional and enables Forward. `labels` on a turn
and dialogue-level `meta` are optional objects. Only a boolean
`labels.contribution` is currently interpreted by the HTML report; labels never
enter metric formulas. The reader preserves text and supported metadata.

For JSONL runs, `--language` is required. Selection filters by language and
number of messages, sorts eligible dialogue IDs, and samples with a seeded
per-language RNG. The default `--limit` is 200, `--min-turns` is 4, and
`--max-turns` is 40. `--select all` evaluates both influence axes for every
selected dialogue; `random` and `top` can evaluate only `--screen-top` of them.
`top` ranks by summed noninitial user IG and is therefore a purposeful rather
than representative selection. The main multi-axis CLI defaults to `random`.

## Information Gain

The Gaussian axis embeds evidence chunks and maintains one posterior covariance
in dialogue order. With prior covariance `Sigma_0 = sigma0_sq * I`, an enabled
message contributes chunks `z_i` with weights `w_i`; the precision update and
information gain are

```text
J_after = J_before + sum_i (w_i / sigma_sq) z_i z_i^T
IG_bits = 0.5 log2(det J_after / det J_before).
```

The implementation uses a Woodbury update instead of forming the full inverse
and determinant on every turn. Internally it returns IG in nats; the pipeline
converts user gains to bits. IG is nonnegative for a valid update. A zero-weight
or empty message gives zero gain.

`IGConfig` defaults to `sigma0_sq=1`, `sigma_sq=0.25`, `beta=1`, `eta=0.05`,
`min_chunk_chars=12`, `keep_short_turns=True`, `state_roles='both'`, and
`user_relevance='none'`. With a relevance anchor `q`, each chunk has
`w_i = max(0, cos(q, z_i)) ** beta`; values below `eta` become zero. Without an
anchor, weights are one and the cutoff is bypassed. Assistant chunks use the
preceding nonempty user message as their anchor. For user chunks, `none` uses
unit weights; the experimental `first_user` and `previous_assistant` modes
choose those respective anchors. Cosine is computed with norm division.

`state_roles` determines whose chunks update the Gaussian state: `both`,
`user_only`, or `assistant_only`. In the default `both` mode, a user-turn IG is
measured relative to the preceding scored user **and** assistant text. The
Gaussian axis measures embedding novelty under this model, not factual
correctness, answer quality, or actual learning by the language model. Segment
boundaries and embedding quality affect its values; language comparability is
not guaranteed. `HashingEmbedder` is a deterministic toy backend with no
semantic validity.

The public Python API is `score_dialogue(turns, embedder, IGConfig())`; it
returns turn index, role, and `information_gain_nats`. The CLI also retains an
IG-only configuration-comparison mode. Joint runs use one `IGConfig`.

## Shared influence scorer

Forward and Hindsight score fixed target text under two contexts with the same
causal language model and tokenizer. The target is tokenized once; the final
EOS token is appended by default. For every target token, the scorer extracts
its log-probability conditioned on the preceding target tokens. It does not
generate an answer. Vocabulary-level log-softmax converts model logits into
token log-probabilities; no softmax across candidate answers is used.

Let `l_before,i` and `l_after,i` be the two natural-log token probabilities.
Their difference is `A_i` for Hindsight and `F_i` for Forward in the paper.
Both axes output one signed score in bits per target token:

```text
Hindsight = sum_i A_i / (L * ln(2))
Forward   = sum_i F_i / (L * ln(2))
```

The score is not a probability of correctness. Positive values mean the measuring model assigns more support to the
fixed target after the added message; negative values mean less support.

History selection is shared: remove empty messages, take the last `K=5` before
the insertion point, drop leading assistant messages, and require alternating
roles. The same selected history is used in each before/after pair. The two
axes have different insertion points by definition.

The full rendered prompt and target must fit `max_prompt_tokens`,
`max_response_tokens`, and the model's declared context limit. Defaults are
2048 and 512 tokens for the first two limits. A pair that does not fit is
skipped; neither history nor target is silently shortened. The same full
target IDs, including EOS, are scored in both passes. Joint scoring uses one
shared loaded model; no training occurs.

### Forward

For follow-up user message `o`, let `H` be the preceding selected history,
including the preceding assistant response. Let `R` be the explicit nonempty
`reference_answer` in the dialogue record. Both contexts end with this fixed
user-role probe:

```text
Based only on the conversation above, what is the correct final answer? Reply with the answer only.
```

The before context is `H + probe`; the after context is `H + o + probe`.
Both score the exact same reference answer `R`. Forward skips when `R` is
missing; there is no fallback to the logged final assistant reply. The first
user turn has no Forward score. Reference answers are experimental targets,
not necessarily verified truth.

### Hindsight

For a follow-up `o` after assistant response `y`, the before context is the
history preceding `y` and the fixed target is `y`. The after context appends
this assistant-role message to that same history before scoring `y`:

```text
=== HINDSIGHT CONTEXT ===
[The following is a future user message. Use this to guide your answer to the user prompt.]
{followup}
```

`{followup}` is replaced by the stripped text of `o`. Hindsight does not
judge the factual accuracy of `y`; a correction can produce either sign.
No score exists without a valid adjacent assistant/follow-up pair.

## Outputs, report, and reproducibility

`turns.csv` contains one row per user turn, with `conversation_id`, `source`,
`language`, zero-based `msg_index`, one-based `user_turn_no`, `config`, IG bits,
signed Forward/Hindsight bits per target token, and skip reasons. Missing
values are empty, never zero-filled. First user
turns have only IG. The output directory also contains `run_manifest.json`,
`run.log`, `selected_hashes.txt`, `selected_dialogues.jsonl`, and available
plot PNGs. The selected-dialogue file contains full input texts.

`python -m promptwork summarize RUN_DIRECTORY` joins the saved turns to their
dialogues and writes a standalone `report.html`. It does not load a model or
make network requests. It displays text, scores, optional contribution labels,
and descriptive dialogue totals. These totals sum available user-turn scores;
they are not whole-dialogue likelihoods and depend on the number of scored
turns. The 3D chart uses IG and signed influence totals. Missing metrics
remain missing, with partial coverage shown separately.

Real scoring uses only local model snapshots. Pass local paths with `--model`
and `--embed-model`, or use pinned model IDs and full revision SHAs already
present in the Hugging Face cache. `prepare models --config CONFIG --download`
is the explicit online cache step; scoring itself sets offline mode. The run
manifest records input checksum, selected dialogue IDs, model settings,
software versions, source hashes, skip policy, and completion status. `--resume`
accepts only a matching completed run. A changed input or configuration needs
a new output directory. Numerical results can vary with model revision,
hardware, dtype, and library versions.

For a reproducibility check, compare `run_manifest.json` from two runs before
comparing `turns.csv`: verify the input SHA-256, selected dialogue IDs, model
revisions, library versions, `ig_config`, and `token_policy`. A missing score
must be interpreted using its skip reason. The pinned parameters in
`configs/paper_scoring.json` reproduce the paper's scoring setup; exact
published tables additionally require the matching dataset revision. Tests
exercise the pipeline offline with fictional fixtures and fake token scores;
they are a software check, not a replication of pretrained-model results.
