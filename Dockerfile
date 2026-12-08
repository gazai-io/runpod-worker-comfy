FROM nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
# Prefer binary wheels over source distributions for faster pip installations
ENV PIP_PREFER_BINARY=1
# Ensures output from python is printed immediately to the terminal without buffering
ENV PYTHONUNBUFFERED=1 
# Speed up some cmake builds
ENV CMAKE_BUILD_PARALLEL_LEVEL=8
# Keep VHS on the imageio-ffmpeg static binary even when a newer system ffmpeg is on PATH.
# VHS otherwise scores system vs imageio ffmpeg and may switch.
ENV VHS_USE_IMAGEIO_FFMPEG=1
# BtbN FFmpeg n8.1.3 GPL (2026-11-29) with libx265 ENABLE_ALPHA for HEVC + Alpha.
# Ubuntu 22.04 apt ffmpeg 4.4 / x265 3.5 cannot encode yuva420p with libx265.
ENV LOGIC_LITE_FFMPEG=/usr/local/ffmpeg-hevc-alpha/bin/ffmpeg
ENV LOGIC_LITE_FFPROBE=/usr/local/ffmpeg-hevc-alpha/bin/ffprobe

# Install minimal dependencies needed for building
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    software-properties-common \
    gpg-agent \
    git \
    wget \
    curl \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    xz-utils \
    ca-certificates \
    && add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install BtbN FFmpeg n8.1.3-1004-g8524289d26 linux64 GPL (autobuild-2026-11-29-12-41).
# SHA256-pinned; build fails if the archive cannot do a 1-frame yuva420p libx265 encode.
RUN curl -fL --retry 3 -o /tmp/ffmpeg-hevc-alpha.tar.xz \
      https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-29-12-41/ffmpeg-n8.1.3-1004-g8524289d26-linux64-gpl-8.1.tar.xz \
    && echo "fde6bb0b4a9b09fd1c8aae19830e20dc4917b569ff9d06267aee94574d381179  /tmp/ffmpeg-hevc-alpha.tar.xz" | sha256sum -c - \
    && mkdir -p /usr/local/ffmpeg-hevc-alpha \
    && tar -xJf /tmp/ffmpeg-hevc-alpha.tar.xz --strip-components=1 -C /usr/local/ffmpeg-hevc-alpha \
    && ln -sf /usr/local/ffmpeg-hevc-alpha/bin/ffmpeg /usr/local/bin/ffmpeg \
    && ln -sf /usr/local/ffmpeg-hevc-alpha/bin/ffprobe /usr/local/bin/ffprobe \
    && rm -f /tmp/ffmpeg-hevc-alpha.tar.xz \
    && /usr/local/bin/ffmpeg -y -hide_banner -loglevel error \
         -f lavfi -i color=c=red@1.0:s=32x32:d=1:r=1,format=rgba \
         -frames:v 1 -c:v libx265 -pix_fmt yuva420p -tag:v hvc1 \
         /tmp/hevc-alpha-probe.mov \
    && test -s /tmp/hevc-alpha-probe.mov \
    && rm -f /tmp/hevc-alpha-probe.mov

# Install pip for Python 3.12 and upgrade it
RUN curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3.12 get-pip.py && \
    python3.12 -m pip install --upgrade pip && \
    rm get-pip.py

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 && \
    update-alternatives --set python3 /usr/bin/python3.12

# Install Python, git and other necessary tools
RUN pip install --upgrade uv \
    && uv venv /opt/venv

# ComfyUI v0.45.0
RUN git clone --depth 1 --branch v0.45.0 https://github.com/Comfy-Org/ComfyUI.git /comfyui \
    && test "$(git -C /comfyui rev-parse HEAD)" = 989d93d0d968e704c589ce0146bb18c77f6b50cc

# Setup virtual environment
ENV PATH="/opt/venv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Clean up to reduce image size
RUN apt-get autoremove -y && apt-get clean -y && rm -rf /var/lib/apt/lists/*

# Add scripts
ADD src/extra_model_paths.yaml /comfyui/extra_model_paths.yaml
ADD src/requirements.txt /requirements.txt
ADD src/create_merge_requirement.py /create_merge_requirement.py
ADD src/start.sh src/restore_snapshot.sh src/rp_handler.py test_input.json ./
ADD src/recreate_comfyui_yaml.py ./

# Optionally copy the snapshot file
ADD *snapshot*.json /

RUN chmod +x /start.sh /restore_snapshot.sh
# Start container
CMD ["/start.sh"]

# Stage 2: Download models
FROM base AS downloader

ARG HUGGINGFACE_ACCESS_TOKEN
ARG MODEL_TYPE

# Change working directory to ComfyUI
WORKDIR /comfyui

# Create necessary directories
RUN mkdir -p models/checkpoints models/vae models/clip models/unet

# # Stage 3: Final image
FROM downloader AS final

# # Copy models from stage 2 to the final image
COPY --from=base /comfyui /comfyui
COPY --from=downloader /comfyui/models /comfyui/models


# Install ComfyUI and custom nodes
RUN git clone https://github.com/gazai-io/comfy_mtb.git /comfyui/custom_nodes/comfy_mtb
RUN git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git /comfyui/custom_nodes/ComfyUI-VideoHelperSuite
RUN git clone https://github.com/1038lab/ComfyUI-RMBG.git /comfyui/custom_nodes/ComfyUI-RMBG
RUN git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git /comfyui/custom_nodes/comfyui_controlnet_aux 
RUN git clone --no-checkout https://github.com/WASasquatch/was-node-suite-comfyui.git /comfyui/custom_nodes/was-node-suite-comfyui && \
    git -C /comfyui/custom_nodes/was-node-suite-comfyui checkout --detach 4de6fe0b0a55a666c591427a8b2ed77296666baf
RUN git clone https://github.com/Yanick112/ComfyUI-ToSVG.git /comfyui/custom_nodes/ComfyUI-ToSVG
RUN git clone https://github.com/Visionatrix/ComfyUI-Gemini.git /comfyui/custom_nodes/ComfyUI-Gemini
RUN git clone https://github.com/kijai/ComfyUI-KJNodes.git /comfyui/custom_nodes/ComfyUI-KJNodes
RUN git clone https://github.com/Clybius/ComfyUI-Extra-Samplers.git /comfyui/custom_nodes/ComfyUI-Extra-Samplers
RUN git clone https://github.com/cubiq/ComfyUI_essentials.git /comfyui/custom_nodes/ComfyUI_essentials
RUN git clone https://github.com/mfg637/ComfyUI-ScheduledGuider-Ext.git /comfyui/custom_nodes/ComfyUI-ScheduledGuider-Ext
RUN git clone https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch.git /comfyui/custom_nodes/ComfyUI-Inpaint-CropAndStitch
RUN git clone https://github.com/endman100/ComfyUI_UltimateSDUpscale_lazyload.git /comfyui/custom_nodes/ComfyUI_UltimateSDUpscale_lazyload
RUN git clone https://github.com/BlenderNeko/ComfyUI_TiledKSampler.git /comfyui/custom_nodes/ComfyUI_TiledKSampler
RUN git clone https://github.com/pythongosssss/ComfyUI-Custom-Scripts.git /comfyui/custom_nodes/ComfyUI-Custom-Scripts
RUN git clone https://github.com/ramyma/A8R8_ComfyUI_nodes.git /comfyui/custom_nodes/A8R8_ComfyUI_nodes
RUN git clone https://github.com/BadCafeCode/masquerade-nodes-comfyui.git /comfyui/custom_nodes/masquerade-nodes-comfyui
RUN git clone https://github.com/kohya-ss/ControlNet-LLLite-ComfyUI.git /comfyui/custom_nodes/ControlNet-LLLite-ComfyUI
RUN git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git /comfyui/custom_nodes/ComfyUI-Impact-Pack
RUN git clone https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git /comfyui/custom_nodes/ComfyUI-Impact-Subpack
RUN git clone https://github.com/kijai/ComfyUI-WanAnimatePreprocess.git /comfyui/custom_nodes/ComfyUI-WanAnimatePreprocess
RUN git clone https://github.com/kijai/ComfyUI-WanVideoWrapper.git /comfyui/custom_nodes/ComfyUI-WanVideoWrapper
RUN git clone https://github.com/aria1th/ComfyUI-LogicUtils.git /comfyui/custom_nodes/ComfyUI-LogicUtils
COPY patches/ComfyUI-QwenVL/ /tmp/ComfyUI-QwenVL-patches/
RUN git clone --no-checkout https://github.com/gazai-io/ComfyUI-QwenVL.git /comfyui/custom_nodes/ComfyUI-QwenVL && \
    git -C /comfyui/custom_nodes/ComfyUI-QwenVL checkout --detach 5e33a8485ec9d0f52ecca71e109c07b83bb2f005 && \
    for patch in /tmp/ComfyUI-QwenVL-patches/*.patch; do \
        git -C /comfyui/custom_nodes/ComfyUI-QwenVL apply "$patch" || exit 1; \
    done
RUN git clone https://github.com/adieyal/comfyui-dynamicprompts.git /comfyui/custom_nodes/comfyui-dynamicprompts
RUN git clone --no-checkout https://github.com/endman100/ComfyUI_logic_lite.git /comfyui/custom_nodes/ComfyUI_logic_lite && \
    git -C /comfyui/custom_nodes/ComfyUI_logic_lite checkout --detach 47e8177e94165fa4dea510d971d03c53175dd391
RUN git clone https://github.com/endman100/ComfyUI-See-through.git /comfyui/custom_nodes/ComfyUI-See-through
RUN git clone https://github.com/endman100/ComfyUI-UnlimitedOCR.git /comfyui/custom_nodes/ComfyUI-UnlimitedOCR
RUN git clone --no-checkout https://github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter.git /comfyui/custom_nodes/ComfyUI-Anima-Ref-Adapter && \
    git -C /comfyui/custom_nodes/ComfyUI-Anima-Ref-Adapter checkout --detach 99c222e1c2da472f4b514583b2dbd1b5afb4bdd9
RUN git clone --no-checkout https://github.com/gazai-io/ComfyUI-FeyNoBg-Matte.git /comfyui/custom_nodes/ComfyUI-FeyNoBg-Matte && \
    git -C /comfyui/custom_nodes/ComfyUI-FeyNoBg-Matte checkout --detach 496a551ad2f0cd0fe6aecf7a4da571e70253d8b7
RUN git clone --no-checkout https://github.com/gazai-io/ComfyUI-TriTagger.git /comfyui/custom_nodes/ComfyUI-TriTagger && \
    git -C /comfyui/custom_nodes/ComfyUI-TriTagger checkout --detach 113be6191ccb1274579937ca29303306df11ea48

# merge all requirements.txt to merged_requirements.txt
RUN python3 /create_merge_requirement.py

# Install merged requirements.txt
RUN uv pip install -U -r "merged_requirements.txt" --torch-backend cu130 \
    && python -c 'import onnxruntime, torch, torchaudio, torchvision; assert torch.version.cuda == "13.0"; assert "CUDAExecutionProvider" in onnxruntime.get_available_providers()' \
    && python -c 'import importlib.metadata as m; d = sorted({x.metadata["Name"].lower() for x in m.distributions() if (x.metadata["Name"] or "").lower().startswith("onnxruntime")}); assert d == ["onnxruntime-gpu"], d'

# Fire OCR model for ComfyUI-UnlimitedOCR. The node also supports extra_model_paths.yaml
# keys unlimited_ocr, llm, and LLM for network-volume overrides.
RUN mkdir -p /comfyui/models/Unlimited-OCR && \
    python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='baidu/Unlimited-OCR', local_dir='/comfyui/models/Unlimited-OCR/baidu-Unlimited-OCR', allow_patterns=['*.json','*.py','*.safetensors','*.md','LICENSE'])"

# Restore the snapshot to install custom nodes
# RUN /restore_snapshot.sh

# ControlNet-LLLite-ComfyUI extra install
RUN wget -O /comfyui/custom_nodes/ControlNet-LLLite-ComfyUI/models/kohya_controllllite_xl_canny_anime.safetensors https://huggingface.co/kohya-ss/controlnet-lllite/resolve/main/controllllite_v01032064e_sdxl_canny_anime.safetensors?download=true
RUN wget -O /comfyui/custom_nodes/ControlNet-LLLite-ComfyUI/models/kohya_controllllite_xl_scribble_anime.safetensors https://huggingface.co/kohya-ss/controlnet-lllite/resolve/main/controllllite_v01032064e_sdxl_fake_scribble_anime.safetensors?download=true

# ComfyUI-Impact-Pack extra install
RUN cd /comfyui/custom_nodes/ComfyUI-Impact-Pack && \
    python install.py

# ComfyUI-Impact-Subpack extra install
RUN cd /comfyui/custom_nodes/ComfyUI-Impact-Subpack && \
    python install.py

# Pre-generate Python bytecode for ComfyUI and installed packages.
RUN python -m compileall -q \
    -x '(/tests?/|/test/|_test\.py$|test_.*\.py$)' \
    /comfyui "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    || true

# rename comfyui_controlnet_aux/config.example.yaml to comfyui_controlnet_aux/config.yaml
# RUN mv /comfyui/custom_nodes/comfyui_controlnet_aux/config.example.yaml /comfyui/custom_nodes/comfyui_controlnet_aux/config.yaml
# yaml annotator_ckpts_path to /workspace/storage/stable_diffusion/models/controlnet
# RUN sed -i 's|annotator_ckpts_path: .*|annotator_ckpts_path: /workspace/storage/stable_diffusion/models/controlnet|' /comfyui/custom_nodes/comfyui_controlnet_aux/config.yaml

# Start container
CMD ["/start.sh"]
