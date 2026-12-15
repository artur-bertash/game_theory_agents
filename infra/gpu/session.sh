#!/usr/bin/env bash
# One GPU session on the L4 server (called by boot.sh): smoke | ladder | quant.
# Results go to results/gpu and are copied to S3 every minute. Everything resumes:
# rerunning a session skips finished games and measurements.
set -uo pipefail
cd /opt/gta || exit 1
export HF_HOME=/opt/hf
SESSION=$1
URL=http://127.0.0.1:8000
VLLM=/opt/vllm/bin/vllm
OUT=results/gpu
mkdir -p $OUT/logs $OUT/nsys

sync_results() { aws s3 sync $OUT "s3://$BUCKET/$OUT" --only-show-errors; }
(while sleep 60; do sync_results || true; done) &
SYNC_PID=$!
SERVER_PID=
stop_server() {
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=; sleep 5; fi
}
trap 'stop_server; kill $SYNC_PID 2>/dev/null; sync_results' EXIT

start_server() { # name, then the command; waits until the model is loaded (max 15 min)
  local name=$1; shift
  echo "== $(date -u +%H:%M) server $name: $*"
  "$@" > "$OUT/logs/vllm-$name.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 180); do
    curl -sf $URL/health > /dev/null && return 0
    kill -0 $SERVER_PID 2> /dev/null || { echo "server $name died, see logs/vllm-$name.log"; SERVER_PID=; return 1; }
    sleep 5
  done
  echo "server $name not ready after 15 min"; stop_server; return 1
}
VLLM_ARGS=(--port 8000 --max-model-len 8192 --gpu-memory-utilization 0.90 --seed 0)
serve() { local name=$1 model=$2; shift 2; start_server "$name" $VLLM serve "$model" "${VLLM_ARGS[@]}" "$@"; }
py() { uv run --frozen python "$@"; }
step() { echo "== $(date -u +%H:%M) $*"; }

NSYS=
find_nsys() { # Nsight Systems: on PATH, bundled with CUDA, or from NVIDIA's package repo
  NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys /usr/local/cuda*/bin/nsys 2> /dev/null | head -1)
  if [ -z "$NSYS" ]; then
    dnf config-manager --add-repo https://developer.download.nvidia.com/devtools/repos/rhel9/x86_64/nvidia-devtools.repo \
      && dnf install -y nsight-systems-cli > /dev/null && NSYS=$(command -v nsys)
  fi
  [ -n "$NSYS" ] && echo "nsys: $NSYS" || echo "nsys not available, skipping profiles"
  [ -n "$NSYS" ]
}

profile() { # name, model, workers, extra vllm args: profile a short benchmark on the server
  local name=$1 model=$2 workers=$3; shift 3
  find_nsys || return 0
  start_server "prof-$name" "$NSYS" profile -o "$OUT/nsys/$name" --force-overwrite true \
    --trace-fork-before-exec=true --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat \
    $VLLM serve "$model" "${VLLM_ARGS[@]}" --profiler-config.profiler cuda "$@" || return 1
  curl -sf -X POST $URL/start_profile
  py scripts/bench.py --label "prof-$name" --workers "$workers" --limit 9 --vllm-url $URL --model "$model" \
    --out $OUT/nsys/bench.jsonl
  curl -sf -X POST $URL/stop_profile
  stop_server
  for rep in "$OUT/nsys/$name"*.nsys-rep; do
    "$NSYS" stats --report cuda_gpu_kern_sum --format csv "$rep" > "${rep%.nsys-rep}-kernels.csv" || true
  done
}

case $SESSION in
smoke) # ~15 min with a tiny model: does every piece work on this machine?
  M=Qwen/Qwen3-0.6B
  serve smoke $M || exit 1
  step entry; py scripts/llm_entry.py --vllm-url $URL --model $M --opponents k92r k36r self --lengths 63 \
    --workers 3 --skip-rank --run-dir $OUT/smoke/entry
  step leans; py scripts/leans.py measure --from $OUT/smoke/entry --vllm-url $URL --model $M --out $OUT/smoke/leans.jsonl
  step bench; py scripts/bench.py --label smoke --limit 5 --vllm-url $URL --model $M --out $OUT/smoke/bench.jsonl
  stop_server
  step profile; profile smoke $M 4
  ;;

ladder) # speed, one change at a time, same 64 games each time; then Nsight on the first and last step
  M=Qwen/Qwen3-8B
  B=$OUT/ladder
  serve nocache $M --no-enable-prefix-caching || exit 1
  step baseline; py scripts/bench.py --label baseline --workers 1 --vllm-url $URL --model $M --out $B/bench.jsonl
  step batched; py scripts/bench.py --label batched --workers 64 --vllm-url $URL --model $M --out $B/bench.jsonl
  stop_server
  serve cache $M || exit 1
  step prefix-cache; py scripts/bench.py --label prefix-cache --workers 64 --vllm-url $URL --model $M \
    --run-dir $B/games/prefix-cache --out $B/bench.jsonl
  step append; py scripts/bench.py --label append --workers 64 --layout append --vllm-url $URL --model $M \
    --out $B/bench.jsonl
  # does the new layout change choices? same situations, both layouts
  step layout-leans
  py scripts/leans.py measure --from $B/games/prefix-cache --vllm-url $URL --model $M --out $B/leans-original.jsonl
  py scripts/leans.py measure --from $B/games/prefix-cache --vllm-url $URL --model $M --layout append \
    --out $B/leans-append.jsonl
  py scripts/leans.py compare $B/leans-original.jsonl $B/leans-append.jsonl > $B/layout-compare.json
  stop_server
  step profiles
  profile baseline $M 1 --no-enable-prefix-caching
  profile best $M 64
  ;;

quant) # full tournaments at 16, 8 and 4 bits, $REPEATS each; then the same-situation comparison
  Q=$OUT/quant
  for spec in fp16:Qwen/Qwen3-8B fp8:Qwen/Qwen3-8B-FP8 int4:Qwen/Qwen3-8B-AWQ; do
    tag=${spec%%:*} M=${spec#*:}
    serve "$tag" "$M" || continue
    for r in $(seq "$REPEATS"); do
      step "$tag run $r"
      py scripts/llm_entry.py --vllm-url $URL --model "$M" --workers 64 --skip-rank --run-dir "$Q/$tag-r$r" \
        || py scripts/llm_entry.py --vllm-url $URL --model "$M" --workers 64 --skip-rank --run-dir "$Q/$tag-r$r"
    done
    step "$tag leans"
    py scripts/leans.py measure --from $Q/fp16-r1 --vllm-url $URL --model "$M" --out "$Q/leans/$tag.jsonl"
    if [ "$tag" = fp16 ]; then # noise floor: same model again, under a different load
      py scripts/leans.py measure --from $Q/fp16-r1 --vllm-url $URL --model "$M" --workers 8 \
        --out $Q/leans/fp16-again.jsonl
    fi
    stop_server
  done
  ;;
*) echo "unknown session $SESSION"; exit 1 ;;
esac
step finished
