#!/usr/bin/env bash
# Colab 上での評価ドライバ。フェーズを分けて呼ぶ。
#   bash bench.sh wait                     # サーバの起動待ち
#   bash bench.sh serve <model> <logname>  # vLLM を起動（既存は kill）
#   bash bench.sh predict <tag> <model> [input] [concurrency]
#   bash bench.sh status <tag>
#   bash bench.sh eval <tag> <model> [input] [label]
set -uo pipefail

ROOT=/content/unsaid
export PYTHONPATH="$ROOT/src"
cd "$ROOT" || exit 1

wait_ready() {
  for i in $(seq 1 180); do
    if curl -sf --max-time 3 http://localhost:8000/v1/models >/dev/null; then
      echo "READY (${i}0s)"
      return 0
    fi
    sleep 10
  done
  echo "NOT READY"
  return 1
}

case "${1:-}" in
  wait)
    wait_ready
    ;;
  serve)
    model="$2"
    log="$3"
    pkill -9 -f vllm.entrypoints || true
    pkill -9 -f api_server || true
    pkill -9 -f 'VLLM::EngineCore' || true
    sleep 8
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
    cd "$ROOT" || exit 1
    nohup python -m vllm.entrypoints.openai.api_server \
      --model "$model" \
      --max-model-len 4096 \
      --dtype float16 \
      --gpu-memory-utilization 0.9 \
      --port 8000 \
      --default-chat-template-kwargs '{"enable_thinking": false}' \
      "${@:4}" > "/content/$log" 2>&1 &
    echo "started $model -> /content/$log $*"
    ;;
  predict)
    tag="$2"
    model="$3"
    input="${4:-data/test.sub600.jsonl}"
    conc="${5:-64}"
    echo "predict tag=$tag model=$model input=$input conc=$conc"
    nohup python scripts/predict.py \
      --input "$input" \
      --output "results/pred-$tag.jsonl" \
      --model "$model" \
      --base-url http://localhost:8000/v1 \
      --concurrency "$conc" \
      --retries 1 \
      --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
      --skip-existing > "/content/p-$tag.log" 2>&1 &
    echo "pid $!"
    ;;
  status)
    tag="$2"
    lines=$(wc -l < "results/pred-$tag.jsonl" 2>/dev/null || echo 0)
    echo "rows=$lines"
    tail -c 300 "/content/p-$tag.log" | tr '\r' '\n' | tail -3 || true
    ;;
  eval)
    tag="$2"
    model="$3"
    input="${4:-data/test.sub600.jsonl}"
    label="${5:-$model}"
    python scripts/evaluate.py \
      --gold "$input" \
      --predictions "results/pred-$tag.jsonl" \
      --out "results/$tag.json" \
      --model "$model" --label "$label" 2>&1 | tail -40
    status=${PIPESTATUS[0]}
    exit "$status"
    ;;
  *)
    echo "usage: bench.sh wait|serve|predict|status|eval"
    exit 2
    ;;
esac
