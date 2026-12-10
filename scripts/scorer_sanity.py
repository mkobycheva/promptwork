"""Sanity checks for the hindsight scorer on a real local snapshot.

Run from the repository root (GPU recommended):
    python scripts/scorer_sanity.py --model /path/to/snapshot --device cuda --dtype bfloat16

What it answers: does the scorer give sane log-probabilities at all?
  A. Shows how the base and hindsight prompts are rendered (look at the tail).
  B. Shows the model's top-5 predictions for the first response token.
  C. Greedy-generates a response and scores it. A working scorer gives
     log-probs near 0 (mean roughly > -1). Much lower means the scoring
     context does not match what the model actually sees.
  D. Compares HFBackend with a naive full-logits computation (must agree).
  E. Compares a padded batch with single-item scoring (must agree).
  F. Scores the invented response of one control case and prints per-token values.
No generation is used by the main pipeline; here it is used only as a probe.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from promptwork.loaders.reader import read_jsonl
from promptwork.token_scoring import HFBackend, batched_logprobs, prompt_ids, response_ids
from promptwork.hindsight import hindsight_messages


def naive_logprobs(model, prompt, response, device):
    """Reference: one full forward pass, logits at n-1+j predict response[j]."""
    ids = torch.tensor([prompt + response], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    n = len(prompt)
    return np.array([logp[n - 1 + j, response[j]].item() for j in range(len(response))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', choices=('cuda', 'mps', 'cpu'), default='cuda')
    parser.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'), default='bfloat16')
    parser.add_argument('--case', default='multiplication')
    parser.add_argument('--tolerance', type=float, default=0.1)
    args = parser.parse_args()

    path = str(Path(args.model).expanduser().resolve())
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=getattr(torch, args.dtype))
    model.to(device=args.device, dtype=getattr(torch, args.dtype)).eval()
    backend = HFBackend.from_loaded_model(model, tok)
    device = backend.device
    dialogue = next(c for c in read_jsonl(Path(__file__).resolve().parents[1] /
        'data/synthetic_dialogues.jsonl') if c['meta']['scenario_id'] == args.case
        and c['meta']['followup_type'] == 'correction')
    print(f"model={path}\nparam dtype={next(model.parameters()).dtype} device={device}")
    print(f"eos_token={tok.eos_token!r} pad_token={tok.pad_token!r}")

    base = prompt_ids(tok, dialogue['turns'][:1])
    hind = prompt_ids(tok, hindsight_messages(dialogue['turns'][:1], dialogue['turns'][2]['content']))
    print('\n[A] base prompt tail:     ', repr(tok.decode(base[-60:])))
    print('[A] hindsight prompt tail:', repr(tok.decode(hind[-110:])))

    inp = torch.tensor([base], device=device)
    with torch.no_grad():
        first = torch.log_softmax(model(input_ids=inp).logits[0, -1].float(), dim=-1)
    top = torch.topk(first, 5)
    print('\n[B] top-5 first response tokens (base):',
          [(tok.decode([i]), round(v, 2)) for v, i in zip(top.values.tolist(), top.indices.tolist())])

    with torch.no_grad():
        out = model.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=24,
                             do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out[0, len(base):].tolist()
    lp_backend = batched_logprobs(backend, [base], [gen], 1)[0]
    lp_naive = naive_logprobs(model, base, gen, device)
    print('\n[C] greedy continuation:', repr(tok.decode(gen)))
    print(f'[C] mean logp of greedy tokens (backend): {lp_backend.mean():.3f}   (expect > about -1)')
    print(f'[D] max |backend - naive| on greedy tokens: {np.abs(lp_backend - lp_naive).max():.4f}')

    resp = response_ids(tok, dialogue['turns'][1]['content'])
    syn_backend = batched_logprobs(backend, [base], [resp], 1)[0]
    syn_naive = naive_logprobs(model, base, resp, device)
    print(f'\n[D] max |backend - naive| on invented response: {np.abs(syn_backend - syn_naive).max():.4f}')

    batch = batched_logprobs(backend, [base, hind], [resp, resp], 2)
    single = batched_logprobs(backend, [base, hind], [resp, resp], 1)
    diff = max(np.abs(a - b).max() for a, b in zip(batch, single))
    print(f'[E] max |padded batch - single|: {diff:.4f}')

    print('\n[F] invented response, base log-probs per token:')
    for token, a, b in zip(tok.convert_ids_to_tokens(resp), syn_backend, syn_naive):
        print(f'   {token!r:>16}  backend={a:8.2f}  naive={b:8.2f}')

    ok_greedy = lp_backend.mean() > -1.0
    ok_agree = max(np.abs(lp_backend - lp_naive).max(), np.abs(syn_backend - syn_naive).max(), diff) < args.tolerance
    print(f'\nGreedy log-probs sane: {ok_greedy} | backend agrees with naive: {ok_agree}')
    print('If the first is False the scoring context does not match the model; '
          'if the second is False the batching/indexing code is wrong.')


if __name__ == '__main__':
    main()
