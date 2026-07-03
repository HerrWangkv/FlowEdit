FROM pytorch/pytorch:2.5.0-cuda12.1-cudnn9-devel

WORKDIR /app

# Runtime image libraries plus git for installing VGGT.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Keep the Diffusers version recommended by the upstream FlowEdit repository.
# PyTorch is supplied by the CUDA base image.
RUN pip install --no-cache-dir \
    accelerate==0.34.2 \
    diffusers==0.30.1 \
    huggingface-hub==0.24.7 \
    transformers==4.44.2 \
    sentencepiece==0.2.0 \
    "protobuf<5" \
    safetensors \
    Pillow \
    pyyaml \
    tqdm

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    einops==0.8.2 \
    && pip install --no-cache-dir --no-deps \
    "git+https://github.com/facebookresearch/vggt.git"

COPY . /app

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

CMD ["python", "run_script.py", "--exp_yaml", "FLUX_exp.yaml"]
