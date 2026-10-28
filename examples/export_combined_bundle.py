"""Package current pilot source + existing prepared JSONL for upload to Colab.

No git commit/push, model weights, venv, or old experiment results are included.
Public-dataset text is included; upload only to your own Colab/Drive account.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def export_bundle(output, config_path):
    config = json.loads(config_path.read_text())
    source = ROOT / config['jsonl']
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['input_sha256']:
        raise ValueError('JSONL differs from the pinned input checksum')
    paths = [config_path, source, source.with_suffix('.manifest.json'), ROOT / 'pyproject.toml',
             ROOT / 'README.md', ROOT / 'examples/wildchat_run.py',
             ROOT / 'examples/prepare_combined_models.py', ROOT / 'demo-andrii/combined.py',
             ROOT / 'demo-andrii/combined_support.py', ROOT / 'demo-andrii/requirements-combined.txt',
             ROOT / 'promptwork/loaders/fixtures/scenarios.json']
    for directory in ['promptwork', 'demo-andrii/pwmeter', 'tests', 'demo-andrii/tests']:
        paths.extend((ROOT / directory).rglob('*.py'))
    paths.extend((ROOT / 'examples').glob('*.py'))
    paths.extend((ROOT / 'docs').glob('*.md'))
    paths.extend((ROOT / 'notebooks').glob('*.ipynb'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        checksums = {}
        for path in sorted(set(paths)):
            relative = path.resolve().relative_to(ROOT)
            contents = path.read_bytes()
            archive.writestr(str(relative), contents)
            checksums[str(relative)] = hashlib.sha256(contents).hexdigest()
        archive.writestr('bundle_manifest.json', json.dumps({'source_sha256': checksums}, indent=2))
    print(f'Wrote {output} ({output.stat().st_size / 1e6:.2f} MB); contains dataset text, no models')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results/combined_colab_bundle.zip', help='New ZIP path; will not overwrite')
    parser.add_argument('--config', default='configs/combined_pilot.json')
    args = parser.parse_args()
    export_bundle(Path(args.out), Path(args.config).resolve())


if __name__ == '__main__':
    main()
