#!/bin/bash -l
#SBATCH -A <your-project>-gpu     # find via `projinfo` - Arrhenius GPU-partition accounts end in "-gpu"
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --exclusive               # Arrhenius's GPU partition is shared by default; this reserves the whole
                                   # GH200 node (4 GPUs) for this job instead of splitting it with others
#SBATCH --gpus=4
#SBATCH -t 0-05:00:00
#SBATCH -J vllm-gpt-oss

# Serves openai/gpt-oss-120b via vLLM's OpenAI-compatible API on a single Arrhenius GPU node (4x NVIDIA GH200).
# See the accompanying tutorial for full setup steps and background on each design choice below.
set -euo pipefail
module purge

export OUT_DIR="vllm-out"

# Get a token at https://huggingface.co/settings/tokens. Needs at least read access.
# NOTE: this file lives in project storage, readable by anyone with access to wherever you put it -
# treat it like any other secret. Consider huggingface-cli login (saves to ~/.cache/huggingface/token,
# private to you under $HOME) instead of hardcoding it here if that's a concern for your project.
export HUGGING_FACE_HUB_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Your project's storage directory - check with `storagequota` if you don't know it.
export PROJ_DIR="/nobackup/proj/disk/<your-project-directory>"

# The project storage ROOT is normally only writable by root/the PI - regular members can't mkdir there
# directly. Use your own private "personal/<username>" subfolder instead (auto-created on first login,
# not readable by other project members), or "shared/" if your team wants a container/cache everyone reuses.
export PERSONAL_DIR="${PROJ_DIR}/personal/<your-username>"

# Model ID rather than a local path - vLLM downloads and caches it into HF_HOME automatically, no manual
# file staging needed. Swap this for any other HF model ID as needed.
export HF_MODEL="openai/gpt-oss-120b"
export HF_HOME="${PERSONAL_DIR}/hf_cache"

# Built once, ahead of time, from an interactive GPU node - see tutorial step "Build the container".
# Arrhenius GPU nodes are aarch64 (Grace ARM CPU + Hopper GPU), NOT x86_64 - a container built on/for
# a different, x86_64 cluster will not run here and must be rebuilt.
export SIF_IMAGE="${PERSONAL_DIR}/vllm/vllm.sif"

# gpt-oss uses OpenAI's "harmony" chat format, which needs a tiktoken vocab file (o200k_base.tiktoken)
# it normally fetches at runtime from openaipublic.blob.core.windows.net. Don't rely on the compute node
# being able to reach that domain at request time - pre-fetch it once (from the login node, which does
# have outbound access) and point vLLM at the local copy instead. See tutorial step "Pre-fetch the tokenizer
# vocab file". Without this you'll hit: "error downloading or loading vocab file".
export TIKTOKEN_ENCODINGS_BASE="${PERSONAL_DIR}/tiktoken"

export API_PORT=1377
export NUM_GPUS=4

vllm_opts=(vllm serve "${HF_MODEL}" --host 0.0.0.0 --port "${API_PORT}" --tensor-parallel-size="${NUM_GPUS}" --max-model-len=10000 --max-num-seqs=16 --enforce-eager --served-model-name "gpt-oss-120b")

mkdir -p "${OUT_DIR}"
# --bind /nobackup:/nobackup: without this, /nobackup is visible inside the container but mounted read-only
# by default, so vLLM can't create the HF_HOME/tiktoken cache dirs there. Without this you'll hit:
# "OSError: Read-only file system: /nobackup".
apptainer exec --nv --bind /nobackup:/nobackup "${SIF_IMAGE}" "${vllm_opts[@]}" > "${OUT_DIR}/vllm.out" 2> "${OUT_DIR}/vllm.err" & VLLM_PID=$!
trap 'kill -TERM "$VLLM_PID" 2>/dev/null; wait "$VLLM_PID" 2>/dev/null' EXIT TERM INT
deadline=$((SECONDS+600))
until grep -q "Application startup complete" "${OUT_DIR}/vllm.out" 2>/dev/null || { command -v curl >/dev/null && curl -fs "http://127.0.0.1:${API_PORT}/v1/models" | grep -q '"data"'; }; do
  kill -0 "$VLLM_PID" 2>/dev/null || { exit 1; }
  (( SECONDS > deadline )) && { exit 1; }
  sleep 2
done
wait "$VLLM_PID"

# Usage:
#   sbatch serve_gpt_oss_template.slurm
#   squeue -u <your-username>      -- find the node it landed on (NODELIST column)
#   scancel <jobid>                -- stop it
