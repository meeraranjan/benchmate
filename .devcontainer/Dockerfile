FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/root/.cargo/bin:/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    ffmpeg \
    git \
    libegl1 \
    libgles2 \
    libgl1 \
    libglfw3 \
    libosmesa6 \
    libudev-dev \
    libx11-6 \
    libxcursor1 \
    libxext6 \
    libxi6 \
    libxinerama1 \
    libxrandr2 \
    libxrender1 \
    mold \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --default-toolchain none \
    && rustup toolchain install 1.100.0 --profile minimal \
        --component clippy --component rustfmt --component rust-analyzer \
    && uv python install 3.14

# LiveKit CLI (`lk`), for the phone camera setup.
RUN curl -sSfL https://get.livekit.io/cli | bash

WORKDIR /root/bm_ws/rua

EXPOSE 8781 8792

CMD ["sleep", "infinity"]