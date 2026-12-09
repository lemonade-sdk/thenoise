# syntax=docker/dockerfile:1
#
# TheNoise as a container: one image per backend, each built by the same script
# that produces (and whose output CI GPU-qualifies) the release bundles — so the
# image carries the identical self-contained stack: a standalone CPython, the
# torch wheels, the compiler Triton JIT-compiles with, and `bin/thenoise`.
# The runtime stage copies that directory onto a bare Ubuntu: no system ROCm, no
# system CUDA, no system Python, and no second copy of the environment setup —
# the launcher still owns LD_LIBRARY_PATH, CC and the MIOpen/AOTriton knobs.
#
#   FLAVOR=rocm  the ROCm wheels of EVERY supported AMD target, so one image
#                runs on Strix Halo, Strix Point, RDNA3, RDNA4 and RDNA2 alike.
#                GFX_ARCH narrows that to one target or family (gfx1151,
#                gfx110X, …) — the wheels carry device-specific code objects.
#   FLAVOR=cuda  the CUDA wheels. No GFX_ARCH: one NVIDIA image.
#
# Build from the repo root (~10 GB, tens of minutes — the wheels are big):
#
#   docker build -f docker/Dockerfile -t thenoise:local .
#   docker build -f docker/Dockerfile --build-arg FLAVOR=cuda -t thenoise-cuda:local .
#
# Prebuilt images are on GHCR, tagged by backend:
# ghcr.io/lemonade-sdk/thenoise:rocm and :cuda (see
# .github/workflows/build-docker-image.yml).

ARG FLAVOR=rocm
ARG GFX_ARCH=all

# ------------------------------------------------------------------ builder --
FROM ubuntu:24.04 AS build
ARG FLAVOR
ARG GFX_ARCH

# gcc is needed only here, for Triton's hip_utils precompile on the ROCm path;
# the CUDA path bundles zig instead and only needs xz to unpack it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl xz-utils \
 && rm -rf /var/lib/apt/lists/*

COPY . /src
ENV THENOISE_ROOT=/opt/thenoise
RUN if [ "$FLAVOR" = cuda ]; then bash /src/build-scripts/build_portable_cuda.sh; \
    else bash /src/build-scripts/build_portable.sh "$GFX_ARCH"; fi

# ------------------------------------------------------------------- runtime --
FROM ubuntu:24.04 AS runtime

# libgomp1: libtorch_cpu.so is linked against libgomp.so.1 and no wheel vendors
# it. libatomic1: the ROCm tracer libraries are linked against it — the same
# missing library portable users hit on Fedora (#29).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates libatomic1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/thenoise /opt/thenoise
ENV PATH=/opt/thenoise/bin:${PATH}

# The launcher exports the bundled library paths itself. Registering them with
# the dynamic loader as well is what makes `docker run --entrypoint python3`
# (the usual way to debug a container) import torch without first reproducing
# the launcher's environment. Every backend's directories are listed; the ones
# this image does not carry are not there to register.
RUN for d in /opt/thenoise/lib/python3.*/site-packages/_rocm_sdk_*/lib \
             /opt/thenoise/lib/python3.*/site-packages/_rocm_sdk_*/lib/llvm/lib \
             /opt/thenoise/lib/python3.*/site-packages/nvidia/*/lib \
             /opt/thenoise/lib/python3.*/site-packages/torch/lib; do \
        { [ -d "$d" ] && echo "$d"; } || true; \
    done > /etc/ld.so.conf.d/thenoise.conf \
 && ldconfig \
 && python3 -c "import torch, torchvision, fastapi, thenoise, av; print('torch', torch.__version__); print('av', av.__version__)"

# MIOpen, Triton, Inductor and the Hub each cache under $HOME or /tmp, which in
# a container means the writable layer a new container starts without. Pointed
# at one /cache volume, so a rebuilt container keeps its compiled kernels. The
# two MIOpen paths are the ROCm image's; the CUDA one never opens them.
ENV MIOPEN_USER_DB_PATH=/cache/miopen \
    MIOPEN_CUSTOM_CACHE_DIR=/cache/miopen \
    TRITON_CACHE_DIR=/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
    HF_HOME=/cache/huggingface

# Checkpoints are not a cache: /cache is documented as the volume you may delete
# to reclaim a machine, and a checkpoint deleted from it takes a re-download of
# its own. HF_HOME stays above for the token and the runtime fetches.
ENV HF_HUB_CACHE=/models

RUN mkdir -p /cache /models /output
WORKDIR /output

COPY --chmod=0755 docker/entrypoint.sh docker/healthcheck.sh /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["serve"]
