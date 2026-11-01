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
from promptwork.loaders.reader import read_jsonl
from promptwork.loaders.selection import select_metadata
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
    metadata, seen, counts = [], set(), Counter()
    for row in read_jsonl(path):
        if row['id'] in seen:
            raise ValueError(f'Duplicate conversation_hash: {row["id"]}')
        seen.add(row['id'])
        counts['scanned'] += 1
        if row['language'].casefold() != language.strip().casefold():
            continue
        counts['language_matched'] += 1
        if not min_turns <= len(row['turns']) <= max_turns:
            counts['message_filter_rejected'] += 1
            continue
        candidates, target = candidates_for_messages(row['turns'], max_chars)
        if len(candidates) < 2 or not any(t['role'] == 'user' for t in row['turns']):
            counts['candidate_filter_rejected'] += 1
            continue
        metadata.append({'id': row['id'], 'language': row['language'], 'n_turns': len(row['turns'])})
    chosen, used = select_metadata(metadata, language, n, 1, seed, 0, sys.maxsize)
    ids = {row['id'] for row in chosen}
    found = {row['id']: row for row in read_jsonl(path) if row['id'] in ids}
    counts['eligible'] = len(metadata)
    counts['selected'] = len(chosen)
    result = []
    for item in chosen:
        row = found[item['id']]
        candidates, target = candidates_for_messages(row['turns'], max_chars)
        result.append({'id': row['id'], 'language': row['language'], 'source': row['source'], 'messages': row['turns'],
                       'candidates': candidates, 'z': target, 'target_source': 'final_assistant_proxy'})
    return result, dict(counts), used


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
    embedder = SentenceTransformerEmbedder(embed_path, device=device,
        batch_size=getattr(args, "embed_batch_size", 32))
    embedder.model.to(dtype=torch.float32)
    embedder.model.max_seq_length = args.max_seq_length
    observer = HFObserver(observer_path, device=device, length_norm=args.length_norm,
                               max_context_tokens=args.max_context_tokens,
                               **({'dtype': dtype} if args.dtype != 'float32' else {}))
    observer.model.to(dtype=dtype)
    observer.temperature = args.temperature
    if args.dtype == 'float32':
        preflight = validate_observer(observer)
    else:
        print('Observer preflight skipped for non-float32 weights.')
        preflight = {'skipped': True, 'reason': 'non-float32 weights'}
    return embedder, observer, {
        'embedder': {'repo': args.embed_model, 'revision': args.embed_revision, 'snapshot_path': embed_path,
                     'dtype': str(next(embedder.model.parameters()).dtype), 'device': str(embedder.model.device),
                     'batch_size': getattr(args, 'embed_batch_size', 32),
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


class NonFiniteScores(ValueError):
    def __init__(self, conversation_id):
        self.conversation_id = conversation_id
        super().__init__(f'Non-finite observer log probabilities for conversation {conversation_id}')


def checked_analyze(messages, candidates, target, observer, conversation_id):
    """Check each observer score vector before downstream metric calculations."""
    from pwmeter import analyze
    original = observer.scores
    def checked(*args, **kwargs):
        values = original(*args, **kwargs)
        if not np.isfinite(values).all():
            raise NonFiniteScores(conversation_id)
        return values
    observer.scores = checked
    try:
        return analyze(messages, candidates, target, observer)
    finally:
        observer.scores = original


HS_COLUMNS = ['hs_mean_A_bits','hs_mean_abs_A_bits','hs_mean_abs_A_null_bits',
              'hs_specificity_bits','hs_n_tokens','hs_truncated']


def rank_correlation(x, y):
    """NumPy Spearman with average tied ranks, dropping unavailable pairs."""
    x, y = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 2:
        return None
    ranks = []
    for values in (x[good],y[good]):
        _, inverse, counts = np.unique(values,return_inverse=True,return_counts=True)
        ranks.append((np.cumsum(counts) - (counts - 1)/2)[inverse])
    if any(np.ptp(r) == 0 for r in ranks):
        return None
    return float(np.corrcoef(*ranks)[0,1])


def hindsight_for_judged(conversations, observer, real, seed):
    from promptwork.hindsight import extract_interactions, score_interactions, FakeBackend, HFBackend
    from promptwork.hindsight.scorer import HINDSIGHT_TEMPLATE
    histories = [{'id':c['id'],'source':c.get('source','fixture'),
                  'language':c['language'],'turns':c['messages']} for c in conversations]
    interactions = extract_interactions(histories, k_messages=5)
    backend = HFBackend.from_loaded_model(observer.model, observer.tok) if real else FakeBackend()
    scored, _, diagnostics = score_interactions(interactions, backend, batch_size=1,
                                               null_control=len(conversations)>=2, seed=seed)
    values = {}
    for row in scored:
        null = row.get('mean_abs_A_null')
        specific = row.get('specificity')
        values[row['id'],row['user_turn_no']] = [row['mean_A_bits'],row['mean_abs_A_bits'],
            null/np.log(2) if null is not None else None,
            specific/np.log(2) if specific is not None else None, row['n_tokens'],
            row['prompt_truncated'] or row['response_truncated']]
    return values, {'k_messages':5,'append_eos':True,'max_response_tokens':512,
                    'max_prompt_tokens':2048,'batch_size':1,'seed':seed,
                    'null_control':len(conversations)>=2,'hindsight_template':HINDSIGHT_TEMPLATE,
                    'eos_token':backend.tokenizer.eos_token,**diagnostics}


def hindsight_summary(df):
    stats = {}
    for name in HS_COLUMNS:
        values = df[name].dropna().astype(float).to_numpy()
        stats[name] = {'mean':float(values.mean()) if len(values) else None,
                       'median':float(np.median(values)) if len(values) else None}
    available = df['hs_mean_abs_A_bits'].notna()
    return {'columns':stats, 'turns_with_hindsight':int(available.sum()),
            'turns_without_hindsight':int((~available).sum()),
            'spearman_with_sem_bits':rank_correlation(df['hs_mean_abs_A_bits'],df['sem_bits']),
            'spearman_with_UIG_bits':rank_correlation(df['hs_mean_abs_A_bits'],df['UIG_bits'])}
