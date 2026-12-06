#!/bin/bash
# Qwen4-35B-A3B (turboderp EXL3 4.17bpw_h5) on exllamav3 1.7.0 + Kyojin kernels (dbrain/exllamav3 strix-point) behind
# TabbyAPI (dbrain/tabbyAPI strix-point) on Strix Point (gfx1150, 96 GB). Runbook: exl3-bench/QWEN4-RUNBOOK.md. Started by exl3-flashnext.service via
# the drop-ins next to this file (install as /etc/systemd/system/<unit>.d/kyojin.conf); same port, API key and
# model id as the llama.cpp flashnext.service it replaces. usage: serve.sh [port]
set -euo pipefail
P=/home/dbrain/dev/tinyfiddler/exl3-prod
PORT="${1:-8765}"
# 1M: needle recall 3/3 up to 1,014,627 tokens, short-context speed unchanged, 47.2 GiB GTT (2026-12-05)
CTX="${EXL3_CTX:-1048576}"
# The tabbyAPI checkout this script lives in (prod, or a dev clone for an A/B: ab-tree.sh AB_TABBY)
TABBY="$(cd "$(dirname "$0")/../.." && pwd)"
CFG="$TABBY/config.yml"
# EXL3_TREE points the server at another exllamav3 build (A/B of a dev tree through this unit)
TREE="${EXL3_TREE:-$P/exllamav3}"

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm EXL3_ROCM_SDK=/opt/rocm
# Without streaming the n-gram table is loaded into RAM and the box swaps
export EXL3_NGRAM_STREAM=1 EXL3_NGRAM_POPULATE=0
# Token embedding rows read from the file on lookup: -0.85 GB anonymous RSS, decode/prefill unchanged (2026-10-27)
export EXL3_EMBED_STREAM="${EXL3_EMBED_STREAM-1}"
# Qwen4 fused MoE: grouped gate/up scan, glue2 dots kernel, finalize at LR 256 (decode 22.2 / 32-34 t/s drafted, 2026-12-05)
export EXL3_GR_GS="${EXL3_GR_GS-1}" EXL3_MOE_GLUE2="${EXL3_MOE_GLUE2-1}" EXL3_GR_FIN2="${EXL3_GR_FIN2-1}"
# Recurrent checkpoints disk-first (0 MB RAM; evicted chain ends go straight to the disk tier): 60 distinct chats held
# server RSS at 6.5 GiB vs 10.5 GiB + 1 GiB swap at 4096, resume/prefill unchanged, ~135 MB disk write per chat (2026-11-06)
RC_MB="${EXL3_RC_MB:-0}"
# Relaxed acceptance of MTP drafts for sampled requests (Kyojin EXL3_SPEC_TYPICAL): temp 1.0 decode 21.2 -> 23.3 t/s, temp 0.6
# long thinking 24.6 -> 25.5; 10 reasoning prompts: no runaways, same answers. Not exact sampling; 0 turns it off (2026-11-16)
export EXL3_SPEC_TYPICAL="${EXL3_SPEC_TYPICAL-1}"
# Two-stage draft head packed for Qwen4's MTP head (tools/qwen/draft2s_pack.py): tier decode ~30 -> 34 t/s
MODEL=Qwen4-35B-A3B-exl3
export EXL3_DRAFT2S="${EXL3_DRAFT2S-$P/models/$MODEL/draft2s.st}"
eval "$(python3 "$(dirname "$0")/kyojin-env.py" "$TREE")"
export PYTHONPATH="$TREE"

cat > "$CFG" <<YML
network:
  host: 0.0.0.0
  port: $PORT
  disable_auth: false
  api_servers: ["OAI"]
  send_tracebacks: true
  sse_ping_interval: 15
logging:
  log_prompt: false
  log_generation_params: false
  log_requests: false
  log_chat_completion_requests: false
model:
  model_dir: $P/models
  model_name: $MODEL
  backend: exllamav3
  inline_model_loading: false
  max_seq_len: $CTX
  cache_size: $CTX
  # FP16 fits at 1M. 8,4 (2026-10-26, 1.6.5, 8K): -3.5 GiB GTT, decode flat, prefill 350 -> 247 t/s (quantized-cache staging)
  cache_mode: ${EXL3_CACHE_MODE:-FP16}
  chunk_size: 4096
  output_chunking: true
  # 2 (2026-12-06, 2x28K): decode 24.5 -> 2x11.2 drafted (acceptance 65% -> 50%), 2x13 plain; prefill split, no gain
  max_batch_size: ${EXL3_MAX_BATCH:-1}
  vision: true
  reasoning: true
  # prompts from the model's own encoder (encoding_qwen4.py, native_chat_encoder auto); replies: tool format auto-detects
  # qwen3_coder, and Qwen's reference parser (qwen4_detector.py) reads tool calls only after </think>
  start_in_reasoning: auto
  tool_calls_in_reasoning: false
draft_model:
  # EXL3_DRAFT_* (A/B only): e.g. a DFlash2 drafter is MODE=model NAME=<dir under tinyfiddler/models> POLICY=default
  draft_mode: ${EXL3_DRAFT_MODE:-mtp}
  draft_model_dir: /home/dbrain/dev/tinyfiddler/models
  draft_model_name: ${EXL3_DRAFT_NAME:-}
  draft_num_tokens: ${EXL3_DRAFT_TOKENS:-7}
  draft_policy: ${EXL3_DRAFT_POLICY:-tier}
  dynamic_draft: ${EXL3_DRAFT_DYNAMIC:-false}
  draft_confidence: ${EXL3_DRAFT_CONFIDENCE:-0.4}
  # exllamav3 1.6.5 sparse draft head columns (EXL3_SPARSE_HEAD, A/B only). With EXL3_DRAFT2S= and 4096 columns: 14.7 vs
  # 20.2 t/s drafted, acceptance 0.38 vs 0.72 (2026-10-26): the tier policy's depth rule reads draft_p, which only draft2s exports
  sparse_draft_head: ${EXL3_SPARSE_HEAD:-0}
sampling:
  temperature:
    override: 1.0
    force: false
  top_k:
    override: 20
    force: false
  top_p:
    override: 0.95
    force: false
  min_p:
    override: 0.0
    force: false
memory:
  cuda_malloc_async: false
  sysmem_kv_cache: 4096
  sysmem_recurrent_cache: $RC_MB
  sysmem_multimodal_cache: 1024
  disk_cache_dir: /home/dbrain/dev/tinyfiddler/.exl3-diskcache-qwen4
  disk_cache_size: 131072
YML

cd "$TABBY"
exec "$P/venv/bin/python" main.py --config "$CFG"
