FROM nvidia/cuda:12.6.3-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv cmake g++ zlib1g-dev libegl1 libgl1 fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/tactile_sim
COPY . .
RUN python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt
ENV PATH="/opt/tactile_sim/.venv/bin:${PATH}" MUJOCO_GL=egl
ARG CUDAARCHS=86
ENV CUDAARCHS=${CUDAARCHS}
RUN bash apps/build.sh
CMD ["bash", "apps/tactile", "test"]

