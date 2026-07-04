# Dockerfile for BTS Digital Twin — 3D Gaussian Splatting pipeline
# Base: NVIDIA CUDA 11.8 + Ubuntu 22.04
# Includes: Python 3.10, PyTorch 2.1, COLMAP, diff-gaussian-rasterization

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Bangkok

# =====================================================================
# System dependencies
# =====================================================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    unzip \
    pkg-config \
    libglew-dev \
    libglfw3-dev \
    libfreeimage-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libsqlite3-dev \
    libeigen3-dev \
    libflann-dev \
    libmetis-dev \
    libboost-all-dev \
    libceres-dev \
    libqt5opengl5-dev \
    libcgal-dev \
    libcgal-qt5-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libomp-dev \
    python3.10 \
    python3.10-dev \
    python3.10-distutils \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# =====================================================================
# Python 3.10 as default
# =====================================================================
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/python3.10 /usr/bin/python3

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# =====================================================================
# Python dependencies
# =====================================================================
COPY requirements.txt /tmp/requirements.txt

# Install PyTorch first (CUDA 11.8 build)
RUN pip install --no-cache-dir torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# Install other Python deps
RUN pip install --no-cache-dir \
    numpy scipy pillow pyyaml tqdm scikit-image plyfile opencv-python \
    matplotlib plotly

# Install diff-gaussian-rasterization and simple-knn (from source)
# These require CUDA toolkit + gcc to compile
RUN pip install --no-cache-dir \
    git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git \
    git+https://github.com/graphdeco-inria/simple-knn.git

# Optional: lpips for perceptual loss
RUN pip install --no-cache-dir lpips || true

# =====================================================================
# COLMAP (optional — for SfM when camera poses not provided)
# =====================================================================
# Note: COLMAP build from source takes ~30 min. For faster builds,
# use pre-built binary if available for your platform.
# RUN git clone https://github.com/colmap/colmap.git /tmp/colmap && \
#     cd /tmp/colmap && mkdir build && cd build && \
#     cmake .. -DCMAKE_BUILD_TYPE=Release && \
#     make -j$(nproc) && \
#     make install && \
#     rm -rf /tmp/colmap

# Alternative: install via apt (older version but faster)
RUN apt-get update && apt-get install -y --no-install-recommends colmap && \
    rm -rf /var/lib/apt/lists/* || true

# =====================================================================
# Workspace setup
# =====================================================================
WORKDIR /workspace

# Copy source code
COPY . /workspace/

# Install in development mode (so `import src` works)
RUN pip install -e . || true

# =====================================================================
# Default command: print usage
# =====================================================================
CMD ["python", "src/pipeline.py", "--help"]

# =====================================================================
# Usage:
#   docker build -t bts-digital-twin .
#   docker run --gpus all -v $(pwd):/workspace bts-digital-twin \
#     python src/pipeline.py \
#       --scene_dir /workspace/data/demo_scene \
#       --output_dir /workspace/results/demo \
#       --config /workspace/configs/demo.yaml
# =====================================================================
