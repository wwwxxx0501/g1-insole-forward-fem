ARG CUDA_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04
FROM ${CUDA_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv cmake g++ zlib1g-dev libegl1 libgl1 fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/tactile_sim
COPY . .
ARG CUDAARCHS=86
RUN python3 -m venv .venv && \
    if [ "$CUDAARCHS" = 120 ]; then \
      .venv/bin/pip install --no-cache-dir --no-deps -r requirements-rtx6000d.txt && .venv/bin/pip check; \
    else .venv/bin/pip install --no-cache-dir -r requirements.txt; fi
ENV PATH="/opt/tactile_sim/.venv/bin:${PATH}" MUJOCO_GL=egl
ENV CUDAARCHS=${CUDAARCHS}
RUN if [ "$CUDAARCHS" = 120 ]; then export TACTILE_CUDA_ROOT=/usr/local/cuda; fi && bash apps/build.sh
CMD ["bash", "apps/tactile", "test"]

