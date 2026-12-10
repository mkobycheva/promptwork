# WildFeedback: Qwen2.5-14B run

Run from the repository root in a Python environment with CUDA-enabled PyTorch
and a BF16-capable GPU; plan for 48 GB VRAM. Actual GPU execution has not yet been
verified. The config pins the model revisions, input checksum and all 50 dialogues.

Copy the private input file to `data/wildfeedback_evaluation.jsonl`.

Install dependencies and download the pinned models once:

```sh
python -m pip install -e '.[data,analysis,neural]'
python -m promptwork prepare models --config configs/wildfeedback_final.json --download
```

Run:

```sh
python -m promptwork score --axes information-gain,forward,hindsight \
  --config configs/wildfeedback_final.json \
  --run-dir results/wildfeedback-qwen14b-final
```

Use a new output directory if one with this name already exists.
Send back the entire `results/wildfeedback-qwen14b-final` directory.
Missing Forward references in 12 dialogues are intentional (`no_reference`).
