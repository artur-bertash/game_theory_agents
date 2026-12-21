#!/usr/bin/env bash
# One GPU session on the GPU server (called by boot.sh): smoke | ladder | quant | inside | awq | kernel | checks.
# Results go to results/gpu, copied to S3 every minute. Tournament runs and leans resume.
set -uo pipefail
cd /opt/gta || exit 1
export HF_HOME=/opt/hf
URL=http://127.0.0.1:8000
VLLM=/opt/vllm/bin/vllm
OUT=results/gpu
mkdir -p $OUT/logs $OUT/nsys
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv > "$OUT/logs/gpu-$1-$(date +%s).csv" # which GPU ran this

sync_results() { aws s3 sync $OUT "s3://$BUCKET/$OUT" --only-show-errors; }
(while sleep 60; do sync_results || true; done) &
SYNC_PID=$!
SERVER_PID=
stop_server() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" && wait "$SERVER_PID"; SERVER_PID=; sleep 5; }
trap 'stop_server; kill $SYNC_PID; sync_results' EXIT

start_server() { # name, then the command; waits for the model to load (max 15 min)
  local name=$1; shift
  echo "== $(date -u +%H:%M) server $name: $*"
  "$@" > "$OUT/logs/vllm-$name.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 180); do
    curl -sf $URL/health > /dev/null && return 0
    kill -0 $SERVER_PID 2> /dev/null || { echo "server $name died, see logs/vllm-$name.log"; SERVER_PID=; return 1; }
    sleep 5
  done
  stop_server; return 1
}
# --generation-config vllm: ignore Qwen's own defaults (top_p 0.95, top_k 20), which would delete any move
# with under 5% probability, i.e. the rare defections this project measures
SERVE_ARGS=(--port 8000 --max-model-len 8192 --gpu-memory-utilization 0.95 --seed 0 --generation-config vllm)
serve() { local name=$1 model=$2; shift 2; start_server "$name" $VLLM serve "$model" "${SERVE_ARGS[@]}" "$@"; }
entry() { uv run --frozen python scripts/llm_entry.py --vllm-url $URL --skip-rank "$@"; }
leans() { uv run --frozen python scripts/leans.py "$@"; }
sampling_ok() { # model, tag: are played moves drawn from the model's own probabilities? If not, nothing here means anything
  uv run --frozen python scripts/sampling_check.py --vllm-url $URL --model "$1" --out "$OUT/sampling/$2.json"
}
step() { echo "== $(date -u +%H:%M) $*"; }
fresh() { echo "$1-$(date +%s)"; } # speed runs always start empty, so their timings are this run's only

profile() { # name, model, then entry args: record 60 s of GPU activity under load with Nsight
  local name=$1 model=$2; shift 2
  NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys 2> /dev/null | head -1)
  [ -n "$NSYS" ] || { echo "no nsys on this machine, skipping profile"; return 0; }
  start_server "prof-$name" "$NSYS" profile -o "$OUT/nsys/$name" --force-overwrite true \
    --trace-fork-before-exec=true --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    $VLLM serve "$model" "${SERVE_ARGS[@]}" --profiler-config.profiler cuda || return 1
  entry --model "$model" --lengths 63 --run-dir "$(fresh $OUT/nsys/games-$name)" "$@" &
  local games=$!
  sleep 30 # past warm-up
  curl -sf -X POST $URL/start_profile; sleep 60; curl -sf -X POST $URL/stop_profile
  pkill -f scripts/llm_entry.py; wait $games # the capture is done; a bare wait would hang on the S3 sync loop
  for _ in $(seq 60); do [ -s "$OUT/nsys/$name.nsys-rep" ] && break; sleep 5; done # stopping earlier loses the report
  sleep 10; stop_server
}

case $1 in
smoke) # ~15 min with a tiny model: does every piece work on this machine?
  M=Qwen/Qwen3-0.6B
  serve smoke $M || exit 1
  step entry; entry --model $M --opponents k92r k36r self --lengths 63 --workers 3 --run-dir $OUT/smoke/entry
  step one-token; entry --model $M --opponents k92r k36r self --lengths 63 --workers 3 --one-token --run-dir $OUT/smoke/one-token
  step sampling; sampling_ok $M smoke || exit 1
  step leans; leans measure --from $OUT/smoke/entry --vllm-url $URL --model $M --out $OUT/smoke/leans.jsonl
  stop_server
  step profile; profile smoke $M --workers 4
  ;;

ladder) # speed, one change at a time, same 64 games (all originals + self, 63 moves); summary.json per step
  M=Qwen/Qwen3-8B
  L=$OUT/ladder
  serve nocache $M --no-enable-prefix-caching || exit 1
  step sampling; sampling_ok $M ladder || exit 1
  step baseline; entry --model $M --lengths 63 --workers 1 --run-dir "$(fresh $L/baseline)"
  step batched; entry --model $M --lengths 63 --workers 64 --run-dir "$(fresh $L/batched)"
  stop_server
  serve cache $M || exit 1
  step prefix-cache; entry --model $M --lengths 63 --workers 64 --run-dir "$(fresh $L/prefix-cache)"
  step append; entry --model $M --lengths 63 --workers 64 --layout append --run-dir "$(fresh $L/append)"
  step one-token; entry --model $M --lengths 63 --workers 64 --one-token --run-dir "$(fresh $L/one-token)"
  step layout-check # does the new layout change choices? same situations, both layouts
  SRC=$(ls -d $L/prefix-cache-* | tail -1)
  leans measure --from "$SRC" --vllm-url $URL --model $M --out $L/leans-original.jsonl
  leans measure --from "$SRC" --vllm-url $URL --model $M --layout append --out $L/leans-append.jsonl
  leans compare $L/leans-original.jsonl $L/leans-append.jsonl > $L/layout-compare.json
  stop_server
  step profiles
  profile baseline $M --workers 1
  profile best $M --workers 64 --one-token
  ;;

quant) # full tournaments at 16, 8 and 4 bits, $REPEATS each, then the same-situation comparison
  Q=$OUT/quant
  for spec in bf16:Qwen/Qwen3-8B int4:Qwen/Qwen3-8B-AWQ fp8:Qwen/Qwen3-8B-FP8; do # int4 before fp8: it matters more if time runs out
    tag=${spec%%:*} M=${spec#*:}
    if ! serve "$tag" "$M"; then
      [ "$tag" = bf16 ] && exit 1 # everything is compared against bf16
      continue
    fi
    step "$tag sampling"; sampling_ok "$M" "$tag" || { stop_server; [ "$tag" = bf16 ] && exit 1; continue; }
    for r in $(seq "$REPEATS"); do
      step "$tag run $r" # a failed match is replayed by the second try
      entry --model "$M" --workers 64 --one-token --run-dir "$Q/$tag-r$r" || entry --model "$M" --workers 64 --one-token --run-dir "$Q/$tag-r$r"
    done
    step "$tag leans"
    leans measure --from $Q/bf16-r1 --vllm-url $URL --model "$M" --out "$Q/leans/$tag.jsonl"
    [ "$tag" = bf16 ] && leans measure --from $Q/bf16-r1 --vllm-url $URL --model "$M" --out $Q/leans/bf16-again.jsonl
    # the append layout alone changes this model's choices, so check the 4-bit effect under both prompts
    leans measure --from $Q/bf16-r1 --vllm-url $URL --model "$M" --layout append --out "$Q/leans/$tag-append.jsonl"
    stop_server
  done
  ;;
inside) # which layers carry the decision, on the situations the 16-bit model itself met (from a finished quant session)
  M=Qwen/Qwen3-8B SRC=$OUT/quant/bf16-r1 I=$OUT/inside
  [ -s $SRC/matches.jsonl ] || { echo "no $SRC: run the quant session first"; exit 1; }
  mkdir -p $I
  research() { uv run --frozen --group research python "$@"; }
  # Qwen's 4-bit release also computes in float16, the original in bfloat16: is that alone enough to change choices?
  if serve fp16 $M --dtype float16; then
    step float16 control; leans measure --from $SRC --vllm-url $URL --model $M --out $OUT/quant/leans/fp16.jsonl
    stop_server
  fi
  step mixed 4/8-bit; research scripts/decision_quant.py --model $M --run-dir $SRC --calib 128 --test 512 --keep 2 4 8 --randoms 8 --batch 16 --out $I/quant.json
  step probe; research scripts/inside_probe.py --model $M --run-dir $SRC --n 600 --alphas -0.5 -0.3 -0.1 0 0.1 0.2 0.3 0.5 --out $I/probe.json
  step steering controls; research scripts/inside_probe.py --model $M --run-dir $SRC --n 400 --layers 18 24 --alphas 0.3 0.5 --controls 20 --out $I/controls.json
  ;;

awq) # why does Qwen's AWQ release shift decisions when plain 4-bit rounding does not? And does a smaller model shift too?
  SRC=$OUT/quant/bf16-r1
  [ -s $SRC/matches.jsonl ] || { echo "no $SRC: run the quant session first"; exit 1; }
  step awq weights in PyTorch
  uv run --frozen --group research python scripts/awq_check.py --model Qwen/Qwen3-8B --awq Qwen/Qwen3-8B-AWQ --leans $OUT/quant/leans --out $OUT/inside/awq.json
  for spec in bf16:Qwen/Qwen3-4B int4:Qwen/Qwen3-4B-AWQ; do
    tag=${spec%%:*} M=${spec#*:}
    serve "4b-$tag" "$M" || continue
    step "4b $tag"; sampling_ok "$M" "4b-$tag" || { stop_server; continue; }
    leans measure --from $SRC --vllm-url $URL --model "$M" --out "$OUT/quant-4b/leans/$tag.jsonl"
    [ "$tag" = bf16 ] && leans measure --from $SRC --vllm-url $URL --model "$M" --out $OUT/quant-4b/leans/bf16-again.jsonl
    stop_server
  done
  ;;

kernel) # the Triton 4-bit matmul: exact? faster than cuBLAS 16-bit and than dequantize-then-matmul? Where does the time go?
  research() { uv run --frozen --group research "$@"; }
  step kernel tests; research python -m pytest -q tests/test_w4_kernel.py || exit 1
  step kernel bench; research python scripts/kernel_bench.py --out $OUT/kernel/bench.json
  NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys 2> /dev/null | head -1)
  [ -n "$NSYS" ] && { step kernel profile; research "$NSYS" profile -o $OUT/kernel/bench --force-overwrite true python scripts/kernel_bench.py --batches 1 64 1024 --out $OUT/kernel/bench-prof.json; }
  ;;

checks) # the controls the reviews asked for: letter swap (int4), speed vs stock vLLM with repeats, kernel vs Marlin
  SRC=$OUT/quant/bf16-r1 Q=$OUT/quant S=$OUT/speed-l4
  [ -s $SRC/matches.jsonl ] || { echo "no $SRC: run the quant session first"; exit 1; }
  step kernel tests; uv run --frozen --group research python -m pytest -q tests/test_w4_kernel.py || exit 1
  step kernel vs marlin; PYTHONPATH=src /opt/vllm/bin/python scripts/kernel_bench.py --out $OUT/kernel/bench-marlin.json
  M=Qwen/Qwen3-8B
  serve bf16 $M || exit 1 # stock settings: prefix cache on, the JSON answer format
  step sampling; sampling_ok $M checks-bf16 || exit 1
  for r in 1 2 3; do # interleaved, so drift on the machine hits both equally
    step "speed run $r"
    entry --model $M --lengths 63 --workers 64 --run-dir "$(fresh $S/stock-r$r)"
    entry --model $M --lengths 63 --workers 64 --one-token --run-dir "$(fresh $S/one-token-r$r)"
  done
  step bf16 swapped; leans measure --from $SRC --vllm-url $URL --model $M --swap --out $Q/leans/bf16-swap.jsonl
  stop_server
  M=Qwen/Qwen3-8B-AWQ
  serve int4 $M || exit 1
  step int4 swapped; leans measure --from $SRC --vllm-url $URL --model $M --swap --out $Q/leans/int4-swap.jsonl
  stop_server
  ;;

*) echo "unknown session $1"; exit 1 ;;
esac
step finished
