# CuQML — CUDA-Q, PyTorch, and a C++ toolchain. Nothing else.
#
# The base image provides CUDA-Q, including the `nvidia` statevector target this repo
# benchmarks against. It ships no PyTorch, so that is layer one.
#
# cuqml/cute/ops.py finds nvcc, the CCCL headers and libcudart itself and derives a
# safe job count from the host's memory, so the build needs no environment variables.
FROM nvcr.io/nvidia/quantum/cuda-quantum:cu13-0.16.0

USER root

RUN python3 -m pip install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu130 \
        "torch==2.12.0+cu130"

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --break-system-packages --no-cache-dir -r /tmp/requirements.txt

# The CuTe backend JIT-compiles cuqml/cute/csrc/*.cu at first use, so the toolchain has to
# be present at run time, not just build time. The headers and nvcc come from
# requirements.txt, which explains why nvcc has to be asked for and pinned; g++ 13.3 and
# ninja 1.11 are what the compile itself runs on. python3-dev is part of that toolchain:
# the kernels and the NVQIR plugins both compile against Python.h, which CUDA-Q's 0.16
# image no longer carries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ ninja-build python3-dev \
    && rm -rf /var/lib/apt/lists/*

# The base image ships CUDA's forward-compatibility driver, cuda-compat-13-0. The container
# toolkit loads it ahead of the host's driver whenever its version is the newer one -- even
# on a host whose R580 driver already runs CUDA 13.0 -- and on a GPU without forward
# compatibility, a GeForce typically, every CUDA call then fails with error 804. Without it
# the host's driver is the one loaded; CUDA 13.0 needs R580 or newer either way.
RUN apt-get purge -y cuda-compat-13-0

# Fail the build if CUDA-Q did not survive the dependency changes above.
RUN python3 -c "import cudaq, torch; \
    assert torch.__version__.startswith('2.12'); \
    print('cudaq', cudaq.__version__.split('(')[0].strip(), '| torch', torch.__version__)"

USER cudaq
WORKDIR /work
