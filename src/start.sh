#!/usr/bin/env bash

# Use libtcmalloc for better memory management
TCMALLOC="$(ldconfig -p | grep -Po "libtcmalloc.so.\d" | head -n 1)"
export LD_PRELOAD="${TCMALLOC}"

# update comfyui yaml to reflect current storage contents
source /opt/venv/bin/activate && python3 /recreate_comfyui_yaml.py

comfyui_args=(--disable-auto-launch --disable-metadata)
if [ "$SERVE_API_LOCALLY" == "true" ]; then
    comfyui_args+=(--listen)
fi

IFS=$' \t\n' read -r -d '' -a optional_args <<< "${COMFYUI_ARGS:-}" || :
if (( ${#optional_args[@]} == 0 )); then
    comfyui_args+=(--use-pytorch-cross-attention)
    optional_args=(--disable-smart-memory)
fi
# Keep the existing word expansion for CUDA_VISIBLE_DEVICES.
comfyui_args+=(--cuda-device $CUDA_VISIBLE_DEVICES --default-device $CUDA_VISIBLE_DEVICES "${optional_args[@]}")

echo "runpod-worker-comfy: Starting ComfyUI"
printf 'runpod-worker-comfy: ComfyUI cmd:'
printf ' %q' python3 /comfyui/main.py "${comfyui_args[@]}"
printf '\n'
source /opt/venv/bin/activate && python3 /comfyui/main.py "${comfyui_args[@]}" &

# Serve the API and don't shutdown the container
echo "runpod-worker-comfy: Starting RunPod Handler"
if [ "$SERVE_API_LOCALLY" == "true" ]; then
    source /opt/venv/bin/activate && python3 -u /rp_handler.py --rp_serve_api --rp_api_host=0.0.0.0
else
    source /opt/venv/bin/activate && python3 -u /rp_handler.py
fi
