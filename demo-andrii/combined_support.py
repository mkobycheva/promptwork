"""Reproducibility helpers for combined; no changes to either metric package."""
from __future__ import annotations

from collections import Counter
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from examples.wildchat_run import select_rows
from pwmeter.observers import Candidate, HFObserver


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Atomic metadata replacement so an interrupted run retains valid JSON."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def candidates_for_messages(messages, max_chars=300):
    """Distinct answer prefixes; target indexes the actual final nonempty reply.

    Final-answer reference is a proxy on WildChat, not independently verified gold.
    """
    texts, last = [], None
    for message in messages:
        if message['role'] == 'assistant':
            text = message['content'].strip()[:max_chars]
            if text:
                if text not in texts:
                    texts.append(text)
                last = texts.index(text)
    return [Candidate(text=text) for text in texts], last


def select_jsonl(path, language, n, seed, min_turns=4, max_turns=20, max_chars=300):
    """Reuse the Gaussian runner's per-language sorted, seeded sample rule.

    One explicitly selected language per combined run; scan all rows before
    sampling. Candidate eligibility is applied before the shared sampler.
    """
    if not language or language.strip().casefold() == 'all' or ',' in language:
        raise ValueError('Combined runs require one explicit --language; run languages separately')
    rows, seen, counts = [], set(), Counter()
    with open(path, encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            conv_hash = row['conversation_hash']
            if conv_hash in seen:
                raise ValueError(f'Duplicate conversation_hash: {conv_hash}')
            seen.add(conv_hash)
            counts['scanned'] += 1
            if row['language'].casefold() != language.strip().casefold():
                continue
            counts['language_matched'] += 1
            # Retain original supported messages, including empty turns, so all
            # semantic runs use the same history and turn numbering.
            turns = [{'role': turn['role'], 'content': turn['content'] or ''}
                     for turn in row['turns'] if turn['role'] in ('user', 'assistant')]
            if not min_turns <= len(row['turns']) <= max_turns:
                counts['message_filter_rejected'] += 1
                continue
            candidates, target = candidates_for_messages(turns, max_chars)
            if len(candidates) < 2 or not any(t['role'] == 'user' for t in turns):
                counts['candidate_filter_rejected'] += 1
                continue
            rows.append({'conversation_hash': conv_hash, 'language': row['language'], 'turns': turns,
                         'candidates': candidates, 'z': target})
    # The message filter was applied against original message count above.
    chosen, used = select_rows(rows, language, n, 1, seed, 0, sys.maxsize)
    counts['eligible'] = len(rows)
    counts['selected'] = len(chosen)
    return [{'id': row['conversation_hash'], 'language': row['language'], 'messages': row['turns'],
             'candidates': row['candidates'], 'z': row['z'], 'target_source': 'final_assistant_proxy'}
            for row in chosen], dict(counts), used


def source_provenance():
    paths = ['promptwork', 'demo-andrii', 'examples', 'configs', 'pyproject.toml']
    hashes = {}
    for name in paths:
        path = ROOT / name
        files = [path] if path.is_file() else path.rglob('*')
        for file in files:
            if file.is_file() and file.suffix in ('.py', '.json', '.toml', '.txt') and not any(
                    part in ('__pycache__', 'results', 'results_combined', '.venv', 'data') for part in file.relative_to(ROOT).parts):
                hashes[str(file.relative_to(ROOT))] = sha256_file(file)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {'git_commit': commit, 'git_dirty': dirty, 'source_sha256': dict(sorted(hashes.items()))}


def versions():
    result = {'python': sys.version.split()[0]}
    for name in ('numpy', 'pandas', 'scipy', 'matplotlib', 'torch', 'transformers',
                 'sentence-transformers', 'huggingface_hub', 'promptwork'):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def cached_snapshot(repo, revision):
    if not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError(f'{repo}: a full pinned model commit SHA is required')
    from huggingface_hub import snapshot_download
    # Match prepare_combined_models.py: documentation is intentionally omitted.
    # New Hub versions check cache completeness against the requested patterns.
    return snapshot_download(
        repo_id=repo, revision=revision, local_files_only=True,
        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken'],
    )


class AuditedEmbedder:
    """Observe actual output norms and untruncated tokenizer lengths."""
    def __init__(self, base, max_seq_length):
        self.base = base
        self.max_seq_length = max_seq_length
        self.norms = []
        self.text_count = self.over_limit = 0

    def embed(self, texts):
        if hasattr(self.base, 'model'):
            tokens = self.base.model.tokenizer(texts, truncation=False, add_special_tokens=True)['input_ids']
            self.over_limit += sum(len(ids) > self.max_seq_length for ids in tokens)
        vectors = self.base.embed(texts)
        self.norms.extend(np.linalg.norm(vectors, axis=1).tolist())
        self.text_count += len(texts)
        return vectors

    def stats(self):
        return {'count': self.text_count, 'min': min(self.norms) if self.norms else None,
                'mean': float(np.mean(self.norms)) if self.norms else None,
                'max': max(self.norms) if self.norms else None,
                'texts_over_token_limit': self.over_limit,
                'length_measure': 'untruncated adapter-tokenizer length, with special tokens'}


class AuditedObserver(HFObserver):
    """Audit observer scoring and use portable negative-count cache cropping.

    The candidate likelihood calculation follows HFObserver; this wrapper uses
    crop(-tokens_added), supported by both old and new Transformers APIs, so the
    underlying pwmeter package can remain unchanged.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix_lengths = []
        self.score_history = []

    def scores(self, messages, candidates):
        torch = self.torch
        base = getattr(self.model, self.model.base_model_prefix)
        head = self.model.get_output_embeddings()
        prompt = torch.tensor([self._prompt_ids(messages)], device=self.device)
        candidate_ids = [self.tok(c.text, add_special_tokens=False)['input_ids'] for c in candidates]
        scores = np.full(len(candidates), -1e9)
        with torch.no_grad():
            context = base(input_ids=prompt, use_cache=True)
            past = context.past_key_values
            first = torch.nn.functional.log_softmax(head(context.last_hidden_state[:, -1]).float(), dim=-1)[0]
            for index, tokens in enumerate(candidate_ids):
                if not tokens:
                    continue
                score = first[tokens[0]].item()
                if len(tokens) > 1:
                    if hasattr(past, 'crop'):
                        cache = past
                    else:
                        import copy
                        cache = copy.deepcopy(past)
                    step = base(input_ids=torch.tensor([tokens[:-1]], device=self.device),
                                past_key_values=cache, use_cache=True)
                    logp = torch.nn.functional.log_softmax(head(step.last_hidden_state).float(), dim=-1)[0]
                    rows = torch.arange(len(tokens) - 1, device=logp.device)
                    score += logp[rows, torch.tensor(tokens[1:], device=logp.device)].sum().item()
                    if hasattr(past, 'crop'):
                        # Remove exactly the added candidate-prefix tokens.
                        # Positive absolute lengths are rejected by newer APIs.
                        past.crop(-(len(tokens) - 1))
                scores[index] = score / len(tokens) if self.length_norm == 'mean' else score
        self.score_history.append(scores.tolist())
        return scores

    def _prompt_ids(self, messages):
        msgs = [{'role': m['role'], 'content': m['content']} for m in messages]
        msgs.append({'role': 'user', 'content': self.probe})
        text = (self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                if getattr(self.tok, 'chat_template', None) else
                '\n'.join(f"{m['role']}: {m['content']}" for m in msgs) + '\nassistant:')
        self.prefix_lengths.append(len(self.tok(text, add_special_tokens=False)['input_ids']))
        return super()._prompt_ids(messages)


def reference_observer_scores(observer, messages, candidates):
    """Short full-forward oracle for checking KV-cache scoring before a real run."""
    torch = observer.torch
    prompt = observer._prompt_ids(messages)
    scores = []
    with torch.no_grad():
        for candidate in candidates:
            tokens = observer.tok(candidate.text, add_special_tokens=False)['input_ids']
            if not tokens:
                raise ValueError('Observer candidate has no tokens')
            ids = torch.tensor([prompt + tokens], device=observer.device)
            logits = observer.model(input_ids=ids, use_cache=False).logits.float()
            logp = torch.log_softmax(logits[0, len(prompt) - 1:-1], dim=-1)
            indices = torch.tensor(tokens, device=logp.device)
            score = logp[torch.arange(len(tokens), device=logp.device), indices].sum().item()
            scores.append(score / len(tokens) if observer.length_norm == 'mean' else score)
    return np.array(scores)


def validate_observer(observer):
    messages = [{'role': 'user', 'content': 'Choose a short answer: A or B C.'}]
    candidates = [Candidate('A'), Candidate('B C')]
    fast = observer.scores(messages, candidates)
    reference = reference_observer_scores(observer, messages, candidates)
    reversed_scores = observer.scores(messages, candidates[::-1])[::-1]
    np.testing.assert_allclose(fast, reference, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fast, reversed_scores, rtol=1e-4, atol=1e-4)
    return {'passed': True, 'atol': 1e-4, 'rtol': 1e-4,
            'max_abs_error': float(np.max(np.abs(fast - reference))),
            'candidate_order_checked': True, 'fast': fast.tolist(), 'reference': reference.tolist()}


def real_models(args):
    """No downloads here: both model revisions must already be cached."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from promptwork import SentenceTransformerEmbedder
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but no GPU is available; select a Colab GPU runtime')
    torch.manual_seed(args.seed)
    embed_path = cached_snapshot(args.embed_model, args.embed_revision)
    observer_path = cached_snapshot(args.observer_model, args.observer_revision)
    dtype = getattr(torch, args.dtype)
    embedder = SentenceTransformerEmbedder(embed_path, device=device)
    embedder.model.to(dtype=dtype)
    embedder.model.max_seq_length = args.max_seq_length
    observer = AuditedObserver(observer_path, device=device, length_norm=args.length_norm,
                               max_context_tokens=args.max_context_tokens)
    observer.model.to(dtype=dtype)
    observer.temperature = args.temperature
    preflight = validate_observer(observer)
    observer.prefix_lengths.clear()
    observer.score_history.clear()
    return embedder, observer, {
        'embedder': {'repo': args.embed_model, 'revision': args.embed_revision, 'snapshot_path': embed_path,
                     'dtype': str(next(embedder.model.parameters()).dtype), 'device': str(embedder.model.device),
                     'normalize_embeddings': True, 'max_seq_length': args.max_seq_length,
                     'prompt_name': None},
        'observer': {'repo': args.observer_model, 'revision': args.observer_revision, 'snapshot_path': observer_path,
                     'dtype': str(next(observer.model.parameters()).dtype), 'device': device,
                     'length_norm': args.length_norm, 'temperature': args.temperature,
                     'max_context_tokens': args.max_context_tokens, 'probe': observer.probe,
                     'tokenizer_class': type(observer.tok).__name__,
                     'chat_template_sha256': hashlib.sha256((observer.tok.chat_template or '').encode()).hexdigest()},
        'observer_preflight': preflight,
        'cuda_device': torch.cuda.get_device_name() if device == 'cuda' else None,
    }
