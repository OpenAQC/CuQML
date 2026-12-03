# CuQML on a plain CUDA image, plus QKAN — the environment for checking that the
# entanglement-free path runs on this backend.
#
# Two things separate this from the Dockerfile at the repo root, and both are deliberate.
#
# The base is NVIDIA's own CUDA image rather than the CUDA-Q one, so CUDA-Q arrives from a
# wheel. That is the whole point: it shows the target is reached the same way whether
# CUDA-Q ships with the image or is installed beside it.
#
# It also carries QKAN, which the root image must not. The root Dockerfile says "CUDA-Q,
# PyTorch, and a C++ toolchain. Nothing else." and still means it — this is a check rig for
# one workload, not the project container, so qkan and the tqdm and matplotlib it brings
# stop here and reach no one who is not running this check.
#
#   docker build -f verify/qkan/Dockerfile -t cuqml-qkan .
#   docker run --rm --gpus all -v "$PWD":/work cuqml-qkan python3 verify/build_check.py
#
# The -v is not optional. cuqml is installed editable against /work rather than copied in,
# so the container runs the checkout you mount there and picks up edits with no rebuild.
# Leave the mount off and importing cuqml raises ModuleNotFoundError, which is the intended
# outcome: there is no snapshot to fall back to and so no way to run stale code by accident.
#
# CUDA 13.2, not 13.1: PyTorch publishes cu130 and cu132 and nothing between them, on both
# the stable and the nightly index, so 13.1 is a toolkit no torch build will ever match.
# 13.2 is the nearest version where the image, the compiler and torch are all the same CUDA.
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

# Ubuntu 24.04 gives Python 3.12, which is what CUDA-Q's >=3.11 and the cu132 cp312 wheels
# both want. g++ and ninja are here for the same reason as in the root image: the CuTe
# kernels JIT-compile from cuqml/cute/csrc/*.cu at first use, so the toolchain has to
# survive into run time, not just build time.
#
# python3-dev is part of that toolchain, not a convenience. The JIT builds a torch C++
# extension, so nvcc compiles against Python.h by way of torch/csrc/python_headers.h;
# python3 alone ships no headers and the build fails at the first source file. The image
# the root Dockerfile starts from happens to carry them, which is why the root image can
# leave this out and this one cannot.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-pip g++ ninja-build \
    && rm -rf /var/lib/apt/lists/*

# torch matched to the base image's CUDA rather than pinned against it.
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu132 \
        "torch==2.13.0+cu132"

# The only CUDA header package this needs from pip. Its two companions in
# requirements.txt are absent on purpose, and would both be wrong here:
#
#   nvidia-cuda-nvcc  — that pin exists because the CUDA-Q image's /usr/local/cuda is a
#       runtime-only tree with no compiler in it. This base is a -devel image, so nvcc and
#       the headers are already present and already agree, at 13.2. Installing the 13.0 pin
#       on top would recreate the exact "CUDA compiler and CUDA toolkit headers are
#       incompatible" failure requirements.txt was written to avoid.
#   cuda-cccl        — the wheel exists because the pip CUDA layout ships CCCL away from
#       cuda_fp16.h, which includes it. A -devel toolkit ships them together, and
#       cuqml/cute/ops.py prepends the wheel's headers when it finds them, so installing a
#       13.0-era CCCL here would put stale headers in front of the toolkit's own.
#
# CUTLASS has no such fallback: the CuTe headers are not part of the CUDA toolkit at any
# version, and cute_kernels.cu is written against them.
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        "nvidia-cutlass==4.2.0.0" \
        "setuptools>=68"

# CUDA-Q, named by its CUDA variant rather than through the `cudaq` selector. That selector
# is an sdist whose hatch_build.py opens libcudart with ctypes at install time and resolves
# to cuda-quantum-cu12 or -cu13 from whatever it finds. Letting a probe inside a GPU-less
# build decide which CUDA-Q lands in the image is a silent substitution, and the wrong
# branch would be discovered later as a wrong answer rather than here as a failure.
#
# 0.16.0 is the version the root Dockerfile's base image ships, so a QKAN result that
# differs cannot be CUDA-Q differing underneath it. Its wheel ships no NVQIR headers, so
# the first `import cuqml` fetches them, once, from CUDA-Q's source at the wheel's commit.
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        "cuda-quantum-cu13==0.16.0"

# QKAN last, so its torch>=2.0 is already satisfied and pip leaves the cu132 build alone.
# The bare package only: the cudaq extra would pull a second CUDA-Q over the one above, and
# cutn-cu13 pulls cuQuantum, which nothing in this check calls.
#
# Both flags are about qkan's optional CuTe extension. Its sdist declares torch as a
# *build* requirement, so that the extension can be compiled against it:
#
#   --no-build-isolation  — otherwise pip installs a second torch, ~2.5 GB, into an
#       isolated build environment, for a build that has nothing to compile once the
#       extension is declined below. The torch installed above already satisfies it.
#   QKAN_SKIP_CUDA_BUILD  — so the extension is declined on purpose, rather than left to
#       qkan's setup.py to build or silently drop depending on which torch it found.
#       Those kernels are QKAN's *classical* GPU path; what is under test here is QKAN
#       reaching this backend through cudaq.set_target("cuqml"), which that path does not
#       touch. Building it would git-clone CUTLASS and compile four architectures for code
#       the check never calls.
RUN QKAN_SKIP_CUDA_BUILD=TRUE python3 -m pip install \
        --break-system-packages --no-cache-dir --no-build-isolation \
        "qkan==0.2.3"

# cuqml, linked to the checkout rather than copied out of it. An editable install records
# an absolute mapping -- cuqml -> /work/cuqml -- so every import in the container resolves
# through whatever is mounted at /work, and an edit on the host is live in the next process
# with nothing to rebuild. That mapping is also why the plain mount is not enough on its
# own: verify/ imports cuqml by name, and running `python3 verify/x.py` puts /work/verify on
# sys.path, never /work.
#
# The copy below exists only so pip has something to record the mapping against, and so the
# guard can run with all four packages importable. It is deleted in the same RUN: what ships
# is the mapping, not the source, and a container started without the mount then fails on
# import instead of silently running a snapshot frozen at build time.
#
# cuqml is imported first on purpose -- it builds its CUDA-Q targets into the wheel's tree
# before cudaq reads them, and loads torch's compiler stack while that is still safe.
COPY pyproject.toml /work/pyproject.toml
COPY cuqml /work/cuqml
RUN python3 -m pip install --break-system-packages --no-cache-dir -e /work \
    && python3 -c "import cuqml, cudaq, torch, qkan; \
        from importlib.metadata import version; \
        assert torch.__version__.startswith('2.13'), torch.__version__; \
        assert torch.version.cuda.startswith('13.2'), torch.version.cuda; \
        print('cudaq', cudaq.__version__.split('(')[0].strip(), \
              '| torch', torch.__version__, \
              '| cuqml', version('cuqml'), \
              '| qkan', version('qkan'))" \
    && rm -rf /work/cuqml /work/pyproject.toml /work/build /work/*.egg-info \
    && python3 -c "import importlib.util; assert importlib.util.find_spec('cuqml') is None, \
        'stub not fully removed: cuqml still resolves with nothing mounted at /work'; \
        print('cuqml -> /work (mount required)')"

WORKDIR /work
