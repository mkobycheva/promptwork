"""Small offline model loader shared by forwards, hindsight and controls.

No neural imports at module import time; callers may share the returned objects.
"""
from pathlib import Path
import re

MODEL_FILES = ['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken']


def cached_snapshot(repo, revision):
    """Resolve a pinned snapshot using only the existing Hub cache."""
    if Path(repo).expanduser().is_dir():
        return str(Path(repo).expanduser().resolve())
    if not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError(f'{repo}: a full pinned model commit SHA is required')
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, revision=revision, local_files_only=True,
                             allow_patterns=MODEL_FILES)


def device_name(device=None):
    """CUDA, then MPS, then CPU when automatic selection is requested."""
    import torch
    if device in (None, 'auto'):
        return ('cuda' if torch.cuda.is_available() else
                'mps' if torch.backends.mps.is_available() else 'cpu')
    if device not in ('cuda', 'mps', 'cpu'):
        raise ValueError('Device must be cuda, mps or cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; select another device')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable; select cpu')
    return device


def load_language_model(model_path, *, device=None, dtype='float32', seed=42):
    """Return (model, tokenizer) from one local snapshot, in eval mode."""
    path = Path(model_path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('model must be an existing local snapshot directory')
    if dtype not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('Unknown model dtype')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    device = device_name(device)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                                               torch_dtype=getattr(torch, dtype))
    model.to(device=device, dtype=getattr(torch, dtype)).eval()
    return model, tokenizer


def load_embedder(path, *, device=None, batch_size=32, max_seq_length=512):
    """Prepare the existing L2-normalized adapter; embedding weights stay float32."""
    import torch
    from .embedders import SentenceTransformerEmbedder
    if device == 'auto':
        device = device_name(device)
    embedder = SentenceTransformerEmbedder(path, device=device, batch_size=batch_size)
    embedder.model.to(dtype=torch.float32)
    embedder.model.max_seq_length = max_seq_length
    return embedder

import json

def prepare_models(config, check_only=False):
    from huggingface_hub import snapshot_download
    paths = {}
    for role, model_key, revision_key in (('embed','embed_model','embed_revision'),
                                           ('model','model','model_revision')):
        repo, revision = config[model_key], config[revision_key]
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError(f'{role}_revision must be a full commit SHA')
        paths[role] = snapshot_download(repo_id=repo, revision=revision,
            local_files_only=check_only,
            allow_patterns=MODEL_FILES)
        print(f'{role}: {repo}@{revision}\n  {paths[role]}')
    return paths



def prepare_main(argv=None):
    """Check pinned caches; only --download explicitly enables online preparation."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args(argv)
    if args.download and args.check_only:
        parser.error('--download and --check-only are mutually exclusive')
    prepare_models(json.loads(Path(args.config).read_text()),check_only=not args.download)
