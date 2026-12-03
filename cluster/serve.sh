#!/usr/bin/env bash
# Start the two vLLM servers (user model + chatbot) in the background and wait until both answer.
# Used by run.sh; can also be run alone:  bash cluster/serve.sh   (stop with: bash cluster/serve.sh stop)
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.env
source "$VENV_DIR/bin/activate"
mkdir -p logs

if [ "${1:-}" = "stop" ]; then
  for f in logs/vllm_user.pid logs/vllm_assistant.pid; do
    [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null && echo "stopped $(cat "$f")"; rm -f "$f"
  done
  exit 0
fi

start() {  # name model gpus tp port maxlen
  local name=$1 model=$2 gpus=$3 tp=$4 port=$5 maxlen=$6
  echo "starting $name: $model on GPU(s) $gpus, port $port"
  CUDA_VISIBLE_DEVICES="$gpus" nohup vllm serve "$model" \
      --host 127.0.0.1 --port "$port" \
      --tensor-parallel-size "$tp" \
      --max-model-len "$maxlen" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      > "logs/vllm_$name.log" 2>&1 &
  echo $! > "logs/vllm_$name.pid"
}

start user "$USER_MODEL" "$USER_GPUS" "$USER_TP" "$USER_PORT" "$USER_MAX_LEN"
start assistant "$ASSISTANT_MODEL" "$ASSISTANT_GPUS" "$ASSISTANT_TP" "$ASSISTANT_PORT" "$ASSISTANT_MAX_LEN"

wait_ready() {  # name port pidfile
  local name=$1 port=$2 pid
  pid=$(cat "logs/vllm_$name.pid")
  for i in $(seq 1 180); do              # up to 30 min (first start downloads the weights)
    if curl -s --noproxy '*' "http://127.0.0.1:$port/v1/models" > /dev/null; then
      echo "$name server ready (port $port)"; return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: $name server died. Last lines of logs/vllm_$name.log:"; tail -n 30 "logs/vllm_$name.log"; return 1
    fi
    sleep 10
  done
  echo "ERROR: $name server not ready after 30 min (see logs/vllm_$name.log)"; return 1
}
wait_ready user "$USER_PORT"
wait_ready assistant "$ASSISTANT_PORT"
