"""Download only the two pinned model snapshots; never prepare/download data.

Online once: python examples/prepare_combined_models.py --config configs/combined_pilot.json
Offline check: add --check-only. Scoring itself always uses local_files_only=True.
"""
import os
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')

import argparse
import json
from pathlib import Path
import re


def prepare_models(config, check_only=False):
    from huggingface_hub import snapshot_download
    paths = {}
    for role in ('embed', 'observer'):
        repo, revision = config[f'{role}_model'], config[f'{role}_revision']
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError(f'{role}_revision must be a full commit SHA')
        paths[role] = snapshot_download(repo_id=repo, revision=revision,
            local_files_only=check_only,
            allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken'])
        print(f'{role}: {repo}@{revision}\n  {paths[role]}')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/combined_pilot.json')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    prepare_models(json.loads(Path(args.config).read_text()), args.check_only)


if __name__ == '__main__':
    main()
