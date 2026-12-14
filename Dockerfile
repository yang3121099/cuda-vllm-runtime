FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PATH="/opt/opd-env/venv-fa/bin:${PATH}"

# Core system tools for fast cloud GPU jobs & SSH container runtimes
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      python3.10 python3.10-venv python3.10-dev \
      curl wget aria2 zstd tar git tmux openssh-server \
      procps psmisc ca-certificates build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd /opt/opd-env

# Install uv for fast, reproducible venv creation
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/usr/local/bin" sh

# Build /opt/opd-env/venv-fa supporting both sm_90 (H100/H200) & sm_120 (RTX PRO 6000 Blackwell)
RUN uv venv --python python3.10 /opt/opd-env/venv-fa && \
    uv pip install --python /opt/opd-env/venv-fa/bin/python \
      --index-url https://download.pytorch.org/whl/cu128 \
      "torch==2.8.0" "torchvision==0.23.0" && \
    uv pip install --python /opt/opd-env/venv-fa/bin/python \
      "vllm==0.10.2" \
      "transformers==4.56.2" "tokenizers==0.22.2" "datasets==4.0.0" "accelerate>=1.0.0" "peft>=0.14.0" \
      "huggingface_hub==0.36.2" "hf_transfer" \
      "math-verify" "latex2sympy2_extended" "scipy" "einops" \
      "sentencepiece" "protobuf" "langdetect" "nltk" "immutabledict" "absl-py" && \
    ABI=$(/opt/opd-env/venv-fa/bin/python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") && \
    echo "Installing FlashAttention 2.8.3 for cxx11abi=${ABI}..." && \
    uv pip install --python /opt/opd-env/venv-fa/bin/python --no-deps \
      "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl" && \
    ln -s /opt/opd-env/venv-fa /opt/opd-env/venv && \
    find /opt/opd-env/venv-fa -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    rm -rf /root/.cache /tmp/*

# Pre-cache tiny public IFEval benchmark jsonl (203 KB) & sanity check imports
RUN mkdir -p /opt/opd-env/data/google__IFEval && \
    curl -fsSL "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl" \
      -o /opt/opd-env/data/google__IFEval/ifeval_input_data.jsonl && \
    /opt/opd-env/venv-fa/bin/python -c \
    "import torch, vllm, flash_attn, transformers, datasets, peft, huggingface_hub, hf_transfer, math_verify; \
     print('RUNTIME_OK', torch.__version__, vllm.__version__, flash_attn.__version__, datasets.__version__)"

WORKDIR /workspace

# === cu128-vllm-v2 Unified Upgrade (Shadow-FT + PTQTP + LLM-Neo) ===
ENV OMP_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false \
    TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0;12.0"

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      rsync jq git-lfs util-linux iproute2 lsof openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && (getent group render >/dev/null 2>&1 || groupadd -r render) && (id -u w85worker >/dev/null 2>&1 || useradd -r -M -s /usr/sbin/nologin -G video,render w85worker) \
    && printf '%s\n' \
      'export HF_HUB_ENABLE_HF_TRANSFER=1' \
      'export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}' \
      'export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}' \
      'export TOKENIZERS_PARALLELISM=false' \
      'export TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0;12.0"' \
      > /etc/profile.d/opd_defaults.sh && chmod 644 /etc/profile.d/opd_defaults.sh

RUN uv pip install --python /opt/opd-env/venv-fa/bin/python --no-deps \
      "zstandard>=0.23.0" "pytest>=8.0.0" pluggy iniconfig packaging tiktoken regex nvidia-ml-py pyyaml \
    && find /opt/opd-env/venv-fa -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && rm -rf /root/.cache /tmp/*

RUN mkdir -p /opt/opd-static/google_ifeval_pkg /opt/opd-static/nltk_data /opt/opd-static/hf_cache \
    && git clone --filter=blob:none --no-checkout https://github.com/google-research/google-research.git /tmp/gr \
    && cd /tmp/gr && git sparse-checkout set instruction_following_eval \
    && git checkout 4f8b1d34ffe4f6440b4ed5a14af16b22699e8546 \
    && cp -r instruction_following_eval /opt/opd-static/google_ifeval_pkg/ \
    && rm -rf /tmp/gr \
    && /opt/opd-env/venv-fa/bin/python -c "import nltk; nltk.download('punkt', download_dir='/opt/opd-static/nltk_data'); nltk.download('punkt_tab', download_dir='/opt/opd-static/nltk_data')" \
    && chmod -R a+rwX /opt/opd-static \
    && /opt/opd-env/venv-fa/bin/python -c \
      "import torch, vllm, flash_attn, hf_transfer, zstandard, pytest, tiktoken, yaml, langdetect, nltk; \
       print('V2_RUNTIME_OK', torch.__version__, vllm.__version__, zstandard.__version__)"
