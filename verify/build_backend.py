#!/usr/bin/env python3
"""Build and install cuqml's CUDA-Q simulation targets.

Compiles cuqml/cute/nvqir_cuqml.cpp and installs the resulting plugins plus the target
files into the CUDA-Q tree: `cuqml`, the state vector, and `cuqml-tensornet`, the tensor
network. One plugin per (method, precision), each method at fp32 and at fp64.

This uses g++ directly rather than CUDA-Q's `nvqir_add_backend` CMake helper: that
helper needs cmake, which this image does not ship, and it buys nothing here because
the translation unit is pure C++ -- every kernel lives on the Python side, so there is
nothing for nvcc to compile.

    python verify/build_backend.py            # build + install
    python verify/build_backend.py --check     # report state, build nothing

Installing writes into the CUDA-Q tree, which is root-owned on the stock image, so the
install step re-runs itself under sudo when needed. That tree is discovered rather than
assumed -- see _find_cudaq -- because CUDA-Q installed from a wheel puts it somewhere
different from CUDA-Q shipped in a container image, and both are first-class.

The plugins compile against the NVQIR headers of the CUDA-Q they load into. A container
image ships them; a wheel, from CUDA-Q 0.16 on, does not, so they are fetched once from
CUDA-Q's own source at the commit the install was built from -- see _headers -- which
needs network access the first time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import posixpath
import re
import shutil
import subprocess
import sys
import sysconfig
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[1]
SOURCE = REPO / "cuqml" / "cute" / "nvqir_cuqml.cpp"
HERE = pathlib.Path(__file__).resolve().parent
TARGET_YMLS = [HERE / "cuqml.yml", HERE / "cuqml-tensornet.yml"]

#: What makes a directory a CUDA-Q tree: the library the plugins link against. A prefix
#: that cannot answer it is not a CUDA-Q tree however plausible its path, so this decides
#: rather than the name -- which is what keeps discovery from silently picking a directory
#: that merely exists and handing g++ a library path it will fail on later.
CUDAQ_MARKER = pathlib.Path("lib") / "libnvqir.so"

#: The header nvqir_cuqml.cpp includes, under a tree's include/.
HEADER = pathlib.Path("nvqir") / "CircuitSimulator.h"

#: Where CUDA-Q's source keeps what an install puts under include/. Measured at the commit
#: CUDA-Q's 0.16.0 image names: every header the plugin reaches is under one of these, and
#: byte-identical to the image's installed copy.
SOURCE_ROOTS = ("runtime", "runtime/include", "cudaq/include",
                "tpls/json/single_include_fwd")
UPSTREAM = "NVIDIA/cuda-quantum"


def _cudaq_candidates() -> list[pathlib.Path]:
    """Every place a CUDA-Q tree is known to live, in precedence order.

    Two layouts are first-class and neither is a fallback for the other. The container
    images put the tree at /opt/nvidia/cudaq. A wheel puts the same lib/ and targets/
    beside the cudaq package, in site-packages, and from CUDA-Q 0.16 on no NVQIR headers
    under include/; _headers fetches those. $CUDA_QUANTUM_PATH is CUDA-Q's own variable
    and comes first, so an explicit choice still overrides both.
    """
    out = []
    env = os.environ.get("CUDA_QUANTUM_PATH")
    if env:
        out.append(pathlib.Path(env))
    out.append(pathlib.Path("/opt/nvidia/cudaq"))
    try:
        import cudaq
    except ImportError:
        pass
    else:
        # <site-packages>/cudaq/__init__.py -> <site-packages>, which holds the lib/ and
        # targets/ the container image puts under /opt/nvidia/cudaq.
        out.append(pathlib.Path(cudaq.__file__).resolve().parent.parent)
    return out


def _find_cudaq() -> pathlib.Path:
    """The CUDA-Q tree, chosen by what it contains rather than by what it is called.

    With nothing matching, the first candidate is returned so ``--check`` can still print
    a report instead of dying; the build refuses by name in main rather than letting a
    missing tree surface as a linker error about a library nobody asked about.
    """
    for base in _cudaq_candidates():
        if (base / CUDAQ_MARKER).is_file():
            return base
    return _cudaq_candidates()[0]


CUDAQ = _find_cudaq()

# (method, precision, registered simulator name), one per entry in a target file's
# configuration matrix -- cuqml.yml's for the state vector, cuqml-tensornet.yml's for the
# tensor network. Both axes are compile-time: NVQIR selects a plugin, not a runtime
# switch, so a method or a precision arrives here as another row rather than as a branch
# inside this one. The method is a target of its own because CUDA-Q's option flags are a
# fixed set -- fp32, fp64, mgpu, mqpu, dep-analysis, qpp -- that rejects any other.
CONFIGS = [
    ("sv", "fp32", "cuqml_sv_fp32"),
    ("sv", "fp64", "cuqml_sv_fp64"),
    ("tn", "fp32", "cuqml_tn_fp32"),
    ("tn", "fp64", "cuqml_tn_fp64"),
]

# A plugin an earlier build installed, under a name this one no longer produces. No
# target selects it, so left in place it would only be an old fp64 build sitting in the
# CUDA-Q tree beside the current one; the install removes it.
STALE = ["libnvqir-cuqml_fp64.so"]

#: Resident memory one plugin's g++ needs, with room to spare: measured at 0.41 GB. A
#: compiler killed for memory leaves no plugin, so the builds that run at once are bounded
#: by memory as well as by cores, as the CUDA extension's are.
_GB_PER_BUILD = 1.0


def _jobs() -> int:
    """Plugin builds to run at once: all of them, where cores and memory allow."""
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError):
        return 1
    return max(1, min(len(CONFIGS), os.cpu_count() or 1, int(mem_gb / _GB_PER_BUILD)))


def _python_include() -> str:
    return sysconfig.get_paths()["include"]


def _python_lib() -> str:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return f"python{version}"


def _python_lib_flags() -> list[str]:
    """Where libpython is, for the linker and the loader both: Python's own LIBDIR, where
    that holds it. A conda, pyenv or uv Python keeps it there, beside the interpreter and
    off both default paths; a distribution's Python keeps it on them, where the flags
    change nothing."""
    libdir = sysconfig.get_config_var("LIBDIR")
    if not libdir or not (pathlib.Path(libdir) / f"lib{_python_lib()}.so").exists():
        return []
    return [f"-L{libdir}", f"-Wl,-rpath,{libdir}"]


def _commit() -> str | None:
    """The commit of NVIDIA/cuda-quantum the installed CUDA-Q was built from, as its
    version string names it; None where it names none."""
    import cudaq

    found = re.search(rf"github\.com/{UPSTREAM} ([0-9a-f]{{40}})", cudaq.__version__)
    return found.group(1) if found else None


def _fetched(commit: str) -> pathlib.Path:
    """Where the headers fetched at ``commit`` are kept: under build/, once per commit."""
    return REPO / "build" / "cudaq-include" / commit


def _get(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(
            f"fetching CUDA-Q's NVQIR headers failed at {url}: {error}\n"
            "The plugins compile against the NVQIR headers of the CUDA-Q they load into. "
            "This one's wheel ships none, so they come from its source on GitHub, which "
            "needs network access once; CUDA-Q's container image ships them instead."
        ) from None


def _fetch(commit: str, dest: pathlib.Path) -> None:
    """Every header the plugin reaches, from nvqir/CircuitSimulator.h through each include
    CUDA-Q's source holds, at ``commit``, into ``dest`` as an install lays them out."""
    tree = json.loads(_get(f"https://api.github.com/repos/{UPSTREAM}/git/trees/{commit}"
                           "?recursive=1"))
    if tree.get("truncated"):
        raise SystemExit(f"GitHub listed {UPSTREAM} at {commit} only in part, so the "
                         "headers the plugin reaches cannot all be found")
    paths = {entry["path"] for entry in tree["tree"] if entry["type"] == "blob"}
    todo, seen, count = [str(HEADER)], set(), 0
    while todo:
        header = todo.pop()
        if header in seen:
            continue
        seen.add(header)
        source = next((f"{root}/{header}" for root in SOURCE_ROOTS
                       if f"{root}/{header}" in paths), None)
        if source is None:
            if header == str(HEADER):
                raise SystemExit(f"{UPSTREAM} at {commit} has no {HEADER} under "
                                 f"{', '.join(SOURCE_ROOTS)}")
            continue  # a system or compiler header, <vector> or <Python.h>
        text = _get(f"https://raw.githubusercontent.com/{UPSTREAM}/{commit}/{source}")
        (dest / header).parent.mkdir(parents=True, exist_ok=True)
        (dest / header).write_bytes(text)
        count += 1
        here = posixpath.dirname(header)
        for quote, name in re.findall(r'^\s*#\s*include\s*(["<])([^>"]+)[>"]',
                                      text.decode(), re.M):
            # A quoted include is looked for beside the file that names it first, as the
            # compiler looks: nvqir/CircuitSimulator.h's "Gates.h" is nvqir/Gates.h.
            if quote == '"':
                todo.append(posixpath.normpath(posixpath.join(here, name)))
            todo.append(name)
    (dest / ".complete").write_text(f"{count} headers from {UPSTREAM} at {commit}\n")
    print(f"  fetched {count} NVQIR headers from {UPSTREAM} at {commit[:12]}")


def _headers() -> pathlib.Path:
    """The include directory the plugins compile against: the tree's own where it ships
    the NVQIR headers, as CUDA-Q's container images do; else CUDA-Q's source at the
    commit the install was built from, fetched once into build/."""
    if (CUDAQ / "include" / HEADER).is_file():
        return CUDAQ / "include"
    import cudaq

    commit = _commit()
    if commit is None:
        raise SystemExit(
            f"CUDA-Q at {CUDAQ} ships no {HEADER}, and its version names no commit of "
            f"{UPSTREAM} to fetch it from: {cudaq.__version__!r}. CUDA-Q's container "
            "image ships the headers."
        )
    dest = _fetched(commit)
    if not (dest / ".complete").is_file():
        _fetch(commit, dest)
    return dest


def build_one(method: str, precision: str, name: str, outdir: pathlib.Path,
              include: pathlib.Path) -> pathlib.Path:
    out = outdir / f"libnvqir-{name}.so"
    cmd = [
        "g++", "-std=c++20", "-fPIC", "-shared", "-O2",
        f"-I{include}",
        f"-I{_python_include()}",
        f"-DCUQML_SIMULATOR_NAME={name}",
        f"-DCUQML_METHOD=\"{method}\"",
        f"-DCUQML_PRECISION=\"{precision}\"",
        str(SOURCE),
        "-o", str(out),
        f"-L{CUDAQ / 'lib'}", "-lnvqir", "-lcudaq-common",
        *_python_lib_flags(), f"-l{_python_lib()}",
    ]
    print(f"  building {out.name} ({method}, {precision})")
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.stdout or done.stderr:
        # The builds run side by side, so each one's compiler output comes whole, under
        # the name of the plugin it belongs to.
        sys.stdout.write(f"  {out.name}:\n{done.stdout}{done.stderr}")
    if done.returncode:
        raise SystemExit(f"building {out.name} failed: g++ exited {done.returncode}\n"
                         f"  {' '.join(cmd)}")
    return out


def install(paths: list[pathlib.Path]) -> None:
    lib_dst = CUDAQ / "lib"
    yml_dst = CUDAQ / "targets"

    def copy(src: pathlib.Path, dst: pathlib.Path) -> None:
        try:
            shutil.copy2(src, dst)
        except PermissionError:
            subprocess.run(["sudo", "cp", str(src), str(dst)], check=True)

    def remove(path: pathlib.Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            return
        except PermissionError:
            subprocess.run(["sudo", "rm", "-f", str(path)], check=True)
        print(f"  removed stale {path.name} from {path.parent}")

    for p in paths:
        copy(p, lib_dst)
        print(f"  installed {p.name} -> {lib_dst}")
    for yml in TARGET_YMLS:
        copy(yml, yml_dst)
        print(f"  installed {yml.name} -> {yml_dst}")
    for name in STALE:
        remove(lib_dst / name)


def report() -> int:
    found = (CUDAQ / CUDAQ_MARKER).is_file()
    print(f"CUDA-Q tree       : {CUDAQ}"
          f"{'' if found else '   <- no ' + str(CUDAQ_MARKER) + ' here'}")
    if (CUDAQ / "include" / HEADER).is_file():
        headers = str(CUDAQ / "include")
    elif found and (commit := _commit()):
        fetched = (_fetched(commit) / ".complete").is_file()
        note = "" if fetched else "   <- fetched at the next build"
        headers = f"{_fetched(commit)}{note}"
    else:
        headers = "none"
    print(f"NVQIR headers     : {headers}")
    print(f"source            : {SOURCE} ({'present' if SOURCE.exists() else 'MISSING'})")
    print(f"g++               : {shutil.which('g++') or 'MISSING'}")
    print(f"python headers    : {_python_include()}")
    print()
    missing = 0
    for *_, name in CONFIGS:
        so = CUDAQ / "lib" / f"libnvqir-{name}.so"
        print(f"  {'ok  ' if so.exists() else 'MISS'}  {so}")
        missing += not so.exists()
    for y in TARGET_YMLS:
        yml = CUDAQ / "targets" / y.name
        print(f"  {'ok  ' if yml.exists() else 'MISS'}  {yml}")
        missing += not yml.exists()
    for name in STALE:
        so = CUDAQ / "lib" / name
        if so.exists():
            print(f"  STALE {so}  <- from an older build; re-run without --check")
    return 1 if missing else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="report install state and exit without building")
    args = ap.parse_args()

    if args.check:
        return report()

    if not SOURCE.exists():
        print(f"error: {SOURCE} not found", file=sys.stderr)
        return 1

    if not (CUDAQ / CUDAQ_MARKER).is_file():
        tried = "\n  ".join(str(c) for c in _cudaq_candidates())
        raise SystemExit(
            f"no CUDA-Q tree found: need {CUDAQ_MARKER} under one of\n  {tried}\n"
            "Install CUDA-Q -- `pip install cudaq`, or its container image -- which puts "
            "the tree in one of those places. A CUDA-Q built elsewhere is found once its "
            "own set_env.sh has run."
        )
    outdir = REPO / "build" / "nvqir"
    outdir.mkdir(parents=True, exist_ok=True)

    print("building the cuqml NVQIR backend")
    include = _headers()
    with concurrent.futures.ThreadPoolExecutor(_jobs()) as pool:
        built = list(pool.map(lambda config: build_one(*config, outdir, include),
                              CONFIGS))
    print("installing")
    install(built)
    print("\ndone. Verify with:")
    print("  python verify/build_backend.py --check")
    print("  python -c \"import cudaq; print([t.name for t in cudaq.get_targets()])\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
