#!/usr/bin/env bash
set -eo pipefail
MODEL_SIZE="$1"   # 4B or 9B
WS=
source "$WS/scripts/env_fastrua.sh"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export VLLM_USE_FLASHINFER_SAMPLER=0

if [[ "$MODEL_SIZE" == "4B" ]]; then
    MODEL_PATH="$WS/Fast-RUA/checkpoints/Fast-RUA-4B-SFT"
    SERVED_NAME="fast-rua-4b-sft"
    MAX_MODEL_LEN=16384
    GPU_MEM_UTIL=0.85
    MAX_NUM_SEQS=8
    MAX_NUM_BATCHED=8192
elif [[ "$MODEL_SIZE" == "9B" ]]; then
    MODEL_PATH="$WS/Fast-RUA/checkpoints/Fast-RUA-9B-SFT"
    SERVED_NAME="fast-rua-9b-sft"
    MAX_MODEL_LEN=8192
    GPU_MEM_UTIL=0.92
    MAX_NUM_SEQS=4
    MAX_NUM_BATCHED=4096
else
    echo "Usage: $0 <4B|9B>" >&2
    exit 1
fi

PIDS=()
cleanup() {
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
    for p in $(ps -eo pid,args | awk '/[v]llm\.entrypoints|[V]LLM::EngineCore|[V]LLM::Worker/ {print $1}'); do
        kill -9 "$p" 2>/dev/null || true
    done
    PIDS=()
    sleep 3
    return 0
}
trap cleanup EXIT

start_server() {
    local devs="$1"
    local tp="$2"
    local port="$3"
    local logf="$4"
    local cache_tag="$5"
    local croot="/tmp/fastrua_cache/${cache_tag}"
    mkdir -p "$croot/triton" "$croot/inductor" "$croot/vllm" "$croot/tmp"
    echo "[suite] Starting vLLM ($SERVED_NAME) devs=$devs tp=$tp port=$port cache=$croot -> $logf"
    CUDA_VISIBLE_DEVICES="$devs" \
    TRITON_CACHE_DIR="$croot/triton" \
    TORCHINDUCTOR_CACHE_DIR="$croot/inductor" \
    VLLM_CACHE_ROOT="$croot/vllm" \
    TMPDIR="$croot/tmp" \
    python -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
        --served-model-name "$SERVED_NAME" \
        --host 127.0.0.1 \
        --port "$port" \
        --tensor-parallel-size "$tp" \
        --dtype bfloat16 \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_NUM_BATCHED" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --limit-mm-per-prompt '{"image":16}' \
        --skip-mm-profiling \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_xml \
        --reasoning-parser qwen3 \
        --default-chat-template-kwargs '{"enable_thinking":false}' \
        --generation-config vllm \
        --override-generation-config '{"temperature":0.0,"max_new_tokens":256}' \
        > "$logf" 2>&1 &
    PIDS+=($!)
}

wait_ready() {
    local port="$1"
    local logf="$2"
    local t0=$(date +%s)
    for i in $(seq 1 240); do
        if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            local t1=$(date +%s)
            echo "[suite] Server on port $port READY in $((t1 - t0))s!"
            return 0
        fi
        local alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then alive=1; fi
        done
        if [[ $alive -eq 0 ]]; then
            echo "[suite] ERROR: Server died before becoming ready! Last 50 lines of $logf:"
            tail -n 50 "$logf"
            exit 1
        fi
        sleep 2
    done
    echo "[suite] ERROR: Timed out waiting for port $port! Last 40 lines of $logf:"
    tail -n 40 "$logf"
    exit 1
}

log_vram() {
    local tag="$1"
    echo "[VRAM $tag] $(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | tr '\n' ' | ')"
}

echo "============================================================"
echo "  BENCHMARK SUITE: Fast-RUA-${MODEL_SIZE}-SFT"
echo "============================================================"

# --- 1. M=1 Single GPU ---
OUT_M1="$WS/results/fastrua_bench/${MODEL_SIZE}_M1_single.json"
if [[ ! -f "$OUT_M1" ]]; then
    cleanup
    start_server "0" 1 18080 "$WS/logs/bench/${MODEL_SIZE}_M1.log" "${MODEL_SIZE}_M1"
    wait_ready 18080 "$WS/logs/bench/${MODEL_SIZE}_M1.log"
    log_vram "${MODEL_SIZE}_M1"
    python "$WS/scripts/bench_fastrua.py" \
        --mode single \
        --urls "http://127.0.0.1:18080" \
        --model "$SERVED_NAME" \
        --tag "${MODEL_SIZE}_M1_single" \
        --warmup 5 --iters 20 --max-tokens 128 \
        --out "$OUT_M1"
else
    echo "[suite] Skipping ${MODEL_SIZE}_M1_single (already exists: $OUT_M1)"
fi

# --- 2. TP=2 Dual GPU ---
OUT_TP2="$WS/results/fastrua_bench/${MODEL_SIZE}_TP2_dual.json"
if [[ ! -f "$OUT_TP2" ]]; then
    cleanup
    start_server "0,1" 2 18080 "$WS/logs/bench/${MODEL_SIZE}_TP2.log" "${MODEL_SIZE}_TP2"
    wait_ready 18080 "$WS/logs/bench/${MODEL_SIZE}_TP2.log"
    log_vram "${MODEL_SIZE}_TP2"
    echo "[TP2 comm info]:"
    grep -iE "custom_all_reduce|p2p|allreduce|nccl" "$WS/logs/bench/${MODEL_SIZE}_TP2.log" | head -n 10 || true
    python "$WS/scripts/bench_fastrua.py" \
        --mode single \
        --urls "http://127.0.0.1:18080" \
        --model "$SERVED_NAME" \
        --tag "${MODEL_SIZE}_TP2_dual" \
        --warmup 5 --iters 20 --max-tokens 128 \
        --out "$OUT_TP2"
else
    echo "[suite] Skipping ${MODEL_SIZE}_TP2_dual (already exists: $OUT_TP2)"
fi

# --- 3. M=2 Dual GPU Temporal Interleaving ---
OUT_M2="$WS/results/fastrua_bench/${MODEL_SIZE}_M2_interleave.json"
if [[ ! -f "$OUT_M2" ]]; then
    cleanup
    # Reuse M1 local cache copied per worker for ultra-fast start & zero race
    if [[ -d "/tmp/fastrua_cache/${MODEL_SIZE}_M1" ]]; then
        rm -rf "/tmp/fastrua_cache/${MODEL_SIZE}_M2_gpu0" "/tmp/fastrua_cache/${MODEL_SIZE}_M2_gpu1"
        cp -a "/tmp/fastrua_cache/${MODEL_SIZE}_M1" "/tmp/fastrua_cache/${MODEL_SIZE}_M2_gpu0"
        cp -a "/tmp/fastrua_cache/${MODEL_SIZE}_M1" "/tmp/fastrua_cache/${MODEL_SIZE}_M2_gpu1"
    fi
    start_server "0" 1 18080 "$WS/logs/bench/${MODEL_SIZE}_M2_gpu0.log" "${MODEL_SIZE}_M2_gpu0"
    start_server "1" 1 18081 "$WS/logs/bench/${MODEL_SIZE}_M2_gpu1.log" "${MODEL_SIZE}_M2_gpu1"
    wait_ready 18080 "$WS/logs/bench/${MODEL_SIZE}_M2_gpu0.log"
    wait_ready 18081 "$WS/logs/bench/${MODEL_SIZE}_M2_gpu1.log"
    log_vram "${MODEL_SIZE}_M2_interleave"
    python "$WS/scripts/bench_fastrua.py" \
        --mode interleave \
        --urls "http://127.0.0.1:18080" "http://127.0.0.1:18081" \
        --model "$SERVED_NAME" \
        --tag "${MODEL_SIZE}_M2_interleave" \
        --warmup 5 --iters 30 --max-tokens 128 \
        --out "$OUT_M2"
else
    echo "[suite] Skipping ${MODEL_SIZE}_M2_interleave (already exists: $OUT_M2)"
fi

cleanup
rm -rf "/tmp/fastrua_cache/${MODEL_SIZE}_"* 2>/dev/null || true
echo "=== SUITE ${MODEL_SIZE} ALL DONE ==="
