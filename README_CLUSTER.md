# PROMPTWORK synthetic dialogues: cluster run

Simulated dialogues: **Qwen2.5-72B** (4-bit) plays the user from a hidden task card and
**OLMo-2-32B-Instruct** answers as a plain chatbot. The code measures what happened: whether
the first answer was right, whether each correction fixed it, and which facts the user gave
in which turn. Output is the team JSONL format (the toolkit's loader reads it), plus a review file
and an RDF knowledge graph.

## What is in the folder
```
synthetic/   generate.py simulate.py worlds.py instructions.py to_rdf.py viewer.html
data/        wildfeedback_selected.jsonl   (the 50 selected real dialogues: tone + real follow-up examples)
cluster/     config.env  setup_env.sh  serve.sh  run.sh  job.sbatch  smoke_test.sh
```
The Python scripts only need the standard library. vLLM is needed to serve the models on the GPUs,
and rdflib for the optional RDF check and queries.

## 1. Copy and unpack
```bash
scp promptwork_synth.zip <user>@<cluster>:~/      # or your project/scratch folder
ssh <user>@<cluster>
unzip promptwork_synth.zip && cd promptwork_synth
bash cluster/smoke_test.sh                         # 10 s, no GPU: checks the scripts run
```

## 2. One-time setup (login node, needs internet)
```bash
# module load python/3.11 cuda/12.1                # if your cluster uses modules
bash cluster/setup_env.sh --download               # venv + vLLM + rdflib, and downloads both models (~100 GB)
```
Set `HF_HOME` in `cluster/config.env` to a big disk (scratch or project), not your home quota.

## 3. Check the GPUs and edit `cluster/config.env`
* **2 x 80 GB** (A100/H100): the default. Each model gets its own GPU.
* **4 x 40-48 GB**: `USER_GPUS="0,1" USER_TP=2 ASSISTANT_GPUS="2,3" ASSISTANT_TP=2`, and `--gres=gpu:4` in `job.sbatch`.
* **1 GPU / quick test**: use the "smaller fallback" lines at the end of config.env (Qwen 14B + OLMo 13B).

In `cluster/job.sbatch`, fill in `--partition` / `--account` for your cluster (see `sinfo`, or ask the admins).

## 4. Run
```bash
sbatch cluster/job.sbatch            # batch job
tail -f logs/slurm_<jobid>.out       # progress: one line per finished dialogue

# or on an interactive GPU node:
bash cluster/run.sh                  # extra flags go to simulate.py, e.g.  --n 20 --families date,hotel
```
`run.sh` starts both vLLM servers, waits until they answer, runs `simulate.py` with
`--workers 16` (dialogues in parallel), exports the RDF graph, and stops the servers.
Each dialogue is written to the JSONL as soon as it is finished, so a job that hits its time
limit keeps everything done so far.

## 5. Results
`results/simulated_<time>.jsonl`, `..._review.md`, `.ttl`. Copy them back:
```bash
scp <user>@<cluster>:~/promptwork_synth/results/simulated_* ~/vscodeprojects/promptwork-repo/data/synthetic/
```
Then open `synthetic/viewer.html` locally and drag the JSONL in.

## Useful settings (config.env)
| Setting | Default | Note |
|---|---|---|
| `N_DIALOGUES` | 200 | about 1-2 h with the default models and 16 workers (rough estimate) |
| `FAMILIES` | all (23) | e.g. `date,schedule,hotel,train,cover_letter,list_n,only_changes,bullets,post` |
| `USER_TURNS` | 3-4 | OLMo 2 has a 4096-token context; longer chats get their oldest turns trimmed for the chatbot |
| `WORKERS` | 16 | more = faster, as long as the GPUs keep up |

## If something fails
* **Server died**: `logs/vllm_user.log` / `logs/vllm_assistant.log`. Out of memory → lower
  `GPU_MEM_UTIL` or `*_MAX_LEN`, or use more GPUs (`*_TP=2`).
* **OLMo 32B not supported**: needs a recent vLLM (`pip install -U vllm`).
* **Port in use**: change `USER_PORT` / `ASSISTANT_PORT`.
* **No internet on GPU nodes**: run `setup_env.sh --download` on the login node first (weights go to `HF_HOME`).
