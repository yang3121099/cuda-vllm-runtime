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
