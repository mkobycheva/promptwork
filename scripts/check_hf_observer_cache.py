"""Manual, offline check of the unchanged HFObserver against full-forward scores.

Does not load the embedding model. No downloads or conversation text in output.
Run manually; CPU is the default. A successful check applies only to the tested
model, Transformers/cache version, precision, device and normalization mode.
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'demo-andrii'))
sys.path.insert(0, str(ROOT))

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--length-norm', choices=('sum', 'mean'), default='mean')
    args = parser.parse_args()
    messages = [
        {'role': 'user', 'content': 'Choose a short description of the sky.'},
        {'role': 'assistant', 'content': 'Consider a clear day or a cloudy night.'},
    ]
    texts = ['The clear blue sky above us.', 'A dark cloudy sky at night.']
    max_difference = None
    error = None
    probe = ''
    # Suppress library progress/model descriptions and avoid accidental prompt echoes.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            import numpy as np
            import torch
            from combined_support import cached_snapshot, reference_observer_scores
            from pwmeter.observers import Candidate, HFObserver
            if args.device == 'mps' and not torch.backends.mps.is_available():
                raise RuntimeError('MPS is not available in this process')
            if args.device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is not available in this process')
            torch.manual_seed(0)
            path = cached_snapshot(MODEL, REVISION)
            observer = HFObserver(path, device=args.device, length_norm=args.length_norm,
                                  max_context_tokens=256)
            observer.model.to(dtype=torch.float32)
            probe = observer.probe
            candidates = [Candidate(text) for text in texts]
            lengths = [len(observer.tok(c.text, add_special_tokens=False)['input_ids']) for c in candidates]
            if len(lengths) != 2 or min(lengths) < 3:
                raise ValueError('Diagnostic requires exactly two candidates with at least three tokens each')
            scores = observer.scores(messages, candidates)
            reference = reference_observer_scores(observer, messages, candidates)
            max_difference = float(np.max(np.abs(scores - reference)))
            if not np.isfinite(scores).all() or not np.isfinite(reference).all():
                raise ValueError('Non-finite scores in cached or reference calculation')
            np.testing.assert_allclose(scores, reference, rtol=1e-4, atol=1e-4)
            # A separate context call must also be independent of candidate order.
            reversed_scores = observer.scores(messages, candidates[::-1])[::-1]
            np.testing.assert_allclose(scores, reversed_scores, rtol=1e-4, atol=1e-4)
        except Exception as exc:
            message = str(exc)
            for text in [probe, *texts, *(m['content'] for m in messages)]:
                if text:
                    message = message.replace(text, '[redacted]')
            message = ' '.join(message.split())[:600]
            error = f'{type(exc).__name__}: {message}'
    if error is None:
        print('HFObserver multi-token scoring: OK')
    else:
        print(f'FAILED: {error}')
    print('Max abs difference (cached vs full forward): ' + (
        f'{max_difference:.8g}' if max_difference is not None else 'not computed (scoring/setup failed)'))
    print(f'Reference tolerance: rtol=atol=1e-4; length_norm={args.length_norm}; device={args.device}; dtype=float32')
    return 1 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
