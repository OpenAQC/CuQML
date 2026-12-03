#!/usr/bin/env python3
"""Build and install cuqml's CUDA-Q simulation targets.

Compiles cuqml/cute/nvqir_cuqml.cpp and installs the resulting plugins plus the target
files into the CUDA-Q tree: `cuqml`, the state vector, and `cuqml-tensornet`, the tensor
network. One plugin per (method, precision), each method at fp32 and at fp64. ``import
cuqml`` does this first, through ensure(), and again whenever the targets are stale.

This uses g++ directly rather than CUDA-Q's `nvqir_add_backend` CMake helper: that
helper needs cmake, which CUDA-Q's image does not ship, and it buys nothing here because
the translation unit is pure C++ -- every kernel lives on the Python side, so there is
nothing for nvcc to compile.

    python cuqml/cute/nvqir.py            # build + install
    python cuqml/cute/nvqir.py --check    # report state, build nothing

Installing writes into the CUDA-Q tree, which is root-owned on the stock image, so where
this user cannot write it the install uses ``sudo -n``, which never asks for a password;
refused that too, it stops before building anything, naming the tree. It replaces each
file rather than writing into it -- a copy under a random name beside it, renamed over it
-- so a process that has the old plugin mapped keeps it, and one that reads the file
meanwhile reads it whole, old or new. Run by hand, it holds the tree's lock while it builds,
as an import does.
That tree is discovered rather than assumed -- see _candidates -- because CUDA-Q installed
from a wheel puts it somewhere different from CUDA-Q shipped in a container image, and
both are first-class.

The plugins compile against the NVQIR headers of the CUDA-Q they load into. A container
image ships them; a wheel, from CUDA-Q 0.16 on, does not, so they are fetched once from
CUDA-Q's source at the commit the install was built from -- see _headers -- into
~/.cache/cuqml, which needs network access the first time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import pathlib
import posixpath
import re
import secrets
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.error
import urllib.request
import warnings

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / "nvqir_cuqml.cpp"
TARGET_YMLS = [HERE / "cuqml.yml", HERE / "cuqml-tensornet.yml"]

#: What an install is built from: a change to any of them leaves it stale.
INPUTS = [SOURCE, *TARGET_YMLS, pathlib.Path(__file__).resolve()]

#: What makes a directory a CUDA-Q tree: the library the plugins link against. A prefix
#: that cannot answer it is not a CUDA-Q tree however plausible its path, so this decides
#: rather than the name -- which is what keeps discovery from silently picking a directory
#: that merely exists and handing g++ a library path it will fail on later.
CUDAQ_MARKER = pathlib.Path("lib") / "libnvqir.so"

#: An install's record, beside the target files. CUDA-Q reads only *.yml files there.
STAMP = pathlib.Path("targets") / "cuqml-build.json"

#: The line the build prints, on its own, where it installed with sudo.
WITH_SUDO = "installed with sudo -n"

#: The header nvqir_cuqml.cpp includes, under a tree's include/.
HEADER = pathlib.Path("nvqir") / "CircuitSimulator.h"

#: Where CUDA-Q's source keeps what an install puts under include/. Measured at the commit
#: CUDA-Q's 0.16.0 image names: every header the plugin reaches is under one of these, and
#: byte-identical to the image's installed copy.
SOURCE_ROOTS = ("runtime", "runtime/include", "cudaq/include",
                "tpls/json/single_include_fwd")
UPSTREAM = "NVIDIA/cuda-quantum"


def _candidates() -> list[tuple[str, pathlib.Path | None]]:
    """Every place a CUDA-Q tree is known to live, in precedence order, each with where
    it came from.

    Two layouts are first-class and neither is a fallback for the other. The container
    images put the tree at /opt/nvidia/cudaq. A wheel puts the same lib/ and targets/
    beside the cudaq package, in site-packages, and from CUDA-Q 0.16 on no NVQIR headers
    under include/; _headers fetches those. Either way CUDA-Q reads its targets from the
    tree of the libnvqir it loads, the one beside the package, so the tree of the cudaq
    this Python imports comes first, found without importing it. $CUDA_QUANTUM_PATH,
    CUDA-Q's own variable, and the image's path follow.
    """
    try:
        spec = importlib.util.find_spec("cudaq")
    except (ImportError, ValueError):
        spec = None
    env = os.environ.get("CUDA_QUANTUM_PATH")
    return [
        # <site-packages>/cudaq/__init__.py -> <site-packages>, which holds the lib/ and
        # targets/ the container image puts under /opt/nvidia/cudaq.
        ("beside the cudaq this Python imports",
         pathlib.Path(spec.origin).resolve().parent.parent if spec and spec.origin else None),
        ("$CUDA_QUANTUM_PATH", pathlib.Path(env) if env else None),
        ("CUDA-Q's container image", pathlib.Path("/opt/nvidia/cudaq")),
    ]


def find_tree() -> pathlib.Path | None:
    """The CUDA-Q tree, chosen by what it contains rather than by what it is called.

    None where nothing matches: the callers refuse by name rather than letting a missing
    tree surface as a linker error about a library nobody asked about.
    """
    return next((base for _, base in _candidates()
                 if base is not None and (base / CUDAQ_MARKER).is_file()), None)


def _no_tree() -> str:
    tried = "\n".join(f"  {where}: {base or 'none'}" for where, base in _candidates())
    return (f"cuqml: no CUDA-Q tree found: need {CUDAQ_MARKER} under one of\n{tried}\n"
            "Install CUDA-Q -- `pip install cudaq`, or its container image -- which puts "
            "the tree in one of those places. A CUDA-Q built elsewhere is found once its "
            "own set_env.sh has run.")


def _cache() -> pathlib.Path:
    """cuqml's directory in the user's cache, as cute/ops.py's: never the package's own
    directory, which a user may not write."""
    return pathlib.Path.home() / ".cache" / "cuqml"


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


def installed_files(tree: pathlib.Path) -> list[pathlib.Path]:
    """The six files an install puts in ``tree``: the four plugins, the two target files."""
    return ([tree / "lib" / f"libnvqir-{name}.so" for *_, name in CONFIGS]
            + [tree / "targets" / yml.name for yml in TARGET_YMLS])


def _as_installed(path: pathlib.Path) -> dict | None:
    """``path`` as the stamp records it, by size and mtime; None where it is missing."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _stamp(tree: pathlib.Path, inputs: dict[str, bytes]) -> dict:
    """The stamp an install into ``tree`` built from ``inputs`` carries, but for the files
    it installs: what it was built from, the libnvqir it links against, and the Python
    whose libpython it links."""
    lib = (tree / CUDAQ_MARKER).stat()
    return {
        "inputs": {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()},
        "libnvqir": {"size": lib.st_size, "mtime_ns": lib.st_mtime_ns},
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def stale(tree: pathlib.Path) -> str | None:
    """Why the targets in ``tree`` are not current, or None where they are: the stamp
    matches what a build would start from now, and all four plugins and both target files
    are in place, each as the stamp records it -- not replaced since, by hand or by an
    older cuqml's build."""
    try:
        have = dict(json.loads((tree / STAMP).read_text()))
    except (OSError, ValueError, TypeError):
        return "not built here yet"
    want = _stamp(tree, {path.name: path.read_bytes() for path in INPUTS})
    changed = [name for key, name in (("inputs", "cuqml"), ("libnvqir", "CUDA-Q"),
                                      ("python", "Python"))
               if have.get(key) != want[key]]
    if changed:
        return f"{' and '.join(changed)} changed"
    now = {path.name: _as_installed(path) for path in installed_files(tree)}
    missing = [name for name, stat in now.items() if stat is None]
    if missing:
        return f"{', '.join(missing)} missing"
    recorded = have.get("installed")
    moved = [name for name, stat in now.items()
             if not isinstance(recorded, dict) or recorded.get(name) != stat]
    return f"{', '.join(moved)} changed since the last build" if moved else None


#: Why this process may not use the targets, once it has been refused: CUDA-Q read them
#: before cuqml found them stale. Kept here, in a module that stays imported after the
#: package's import fails, so that every later import of cuqml in the process -- a retried
#: cell, or the plugin's own import of cuqml._bridge -- is refused the same way.
_refused: str | None = None

#: What flock raises where the file system has no locks, as Lustre mounted with noflock.
NO_FLOCK = {errno.ENOSYS, errno.ENOLCK, errno.EOPNOTSUPP}


def ensure() -> None:
    """Make the targets current in the CUDA-Q this Python imports. ``import cuqml`` calls
    this, and it never imports cudaq: CUDA-Q reads its targets once, at that import.

    Current, they cost a few stat calls and four small hashes. Stale, they are built and
    installed by this file run as a script in a child process, which imports no part of
    cuqml and so cannot recurse, under a lock on the tree, so that two imports do not
    build at once; stderr says so. Where cudaq was imported first, the process is refused
    from the moment this finds them stale: the build still runs, and this import then
    raises the refusal, or the build's own error where the build fails; every later import
    of cuqml in the process raises the refusal.
    """
    global _refused
    if _refused is not None:
        raise ImportError(_refused)
    tree = find_tree()
    if tree is None:
        raise ImportError(_no_tree())
    if stale(tree) is None:
        return
    if "cudaq" in sys.modules:
        # Set before the build, so that it stands whatever the build does.
        _refused = (
            f"cuqml: its CUDA-Q targets in {tree} were not current when cudaq read them, "
            "so this process cannot use them: CUDA-Q reads its targets once, when cudaq is "
            "imported, and this process imported cudaq before cuqml. Start a new process, "
            "and import cuqml before cudaq."
        )
    held = _lock(tree)
    try:
        why = stale(tree)              # another process may have built them meanwhile
        if why is not None:
            _build(tree, why, held)
    finally:
        if held is not None:
            os.close(held)
    if _refused is not None:
        raise ImportError(_refused)


def _lock(tree: pathlib.Path) -> int | None:
    """The descriptor that holds the lock on ``tree`` for a build, once any build under way
    is done; None where the file system has no locks, which stderr says.

    On the tree itself, which every user of this CUDA-Q can open, so that no two builds
    install into it at once, whoever runs them: flock needs read access only. The lock is
    held until every process holding the descriptor has closed it. Without one, two builds
    may both run. Each file is installed whole, by a rename, and each stamp vouches only for
    the files its own install wrote, so where two installs interleave the targets read as
    stale: the import that finds them so says another build ran at the same time, and the
    next import builds them again.
    """
    path = tree / "targets"
    try:
        held = os.open(path, os.O_RDONLY)
    except OSError as error:
        raise ImportError(f"cuqml: cannot open {path} to lock it ({error.strerror}): "
                          "building the targets needs read access to it") from None
    try:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"cuqml: waiting for another build of the targets in {tree}",
                  file=sys.stderr, flush=True)
            fcntl.flock(held, fcntl.LOCK_EX)
    except OSError as error:
        os.close(held)
        if error.errno not in NO_FLOCK:
            raise ImportError(f"cuqml: cannot lock {path} ({error.strerror}): building the "
                              "targets needs flock on it, so that no two builds run at "
                              "once") from None
        print(f"cuqml: cannot lock {path} ({error.strerror}); building without a lock",
              file=sys.stderr, flush=True)
        return None
    except BaseException:
        os.close(held)
        raise
    return held


def _build(tree: pathlib.Path, why: str, held: int | None) -> None:
    """Build and install the targets into ``tree``, saying so on stderr: this file run as
    a script, in a child process. The child is handed ``held``, the descriptor holding the
    tree's lock, so that the lock lasts as long as the child does, should this process end
    first."""
    what = "the CUDA-Q targets cuqml and cuqml-tensornet"
    print(f"cuqml: building {what} for {tree} ({why})", file=sys.stderr, flush=True)
    start = time.monotonic()
    fds = () if held is None else (held,)
    done = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()),
                           *(f"--locked={fd}" for fd in fds)], pass_fds=fds,
                          capture_output=True, text=True, errors="replace")
    if done.returncode:
        said = (done.stdout + done.stderr).strip()
        raise ImportError(f"cuqml: building {what} for {tree} failed:\n"
                          f"{said or f'the build exited {done.returncode}'}")
    if (why := stale(tree)) is not None:
        if held is None:
            raise ImportError(f"cuqml: {tree} has no file locks, and another build installed "
                              f"into it while this one ran ({why}): import cuqml again, and "
                              "it builds them once more.")
        raise ImportError(f"cuqml: the build finished, and {tree} is still not "
                          f"current ({why}). It said:\n{done.stdout.strip()}")
    sudo = " with sudo" if WITH_SUDO in done.stdout.splitlines() else ""
    print(f"cuqml: installed {what} into {tree} in "
          f"{time.monotonic() - start:.1f} s{sudo}", file=sys.stderr, flush=True)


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
    with warnings.catch_warnings():    # what CUDA-Q says on import is not this build's
        warnings.simplefilter("ignore")
        import cudaq

    found = re.search(rf"github\.com/{UPSTREAM} ([0-9a-f]{{40}})", cudaq.__version__)
    return found.group(1) if found else None


def _fetched(commit: str) -> pathlib.Path:
    """Where the headers fetched at ``commit`` are kept: in the user's cache, once per
    commit."""
    return _cache() / "cudaq-include" / commit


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


def _headers(tree: pathlib.Path) -> pathlib.Path:
    """The include directory the plugins compile against: the tree's own where it ships
    the NVQIR headers, as CUDA-Q's container images do; else CUDA-Q's source at the
    commit the install was built from, fetched once into the user's cache."""
    if (tree / "include" / HEADER).is_file():
        return tree / "include"
    commit = _commit()
    if commit is None:
        import cudaq

        raise SystemExit(
            f"CUDA-Q at {tree} ships no {HEADER}, and its version names no commit of "
            f"{UPSTREAM} to fetch it from: {cudaq.__version__!r}. CUDA-Q's container "
            "image ships the headers."
        )
    dest = _fetched(commit)
    if not (dest / ".complete").is_file():
        _fetch(commit, dest)
    return dest


def build_one(method: str, precision: str, name: str, outdir: pathlib.Path,
              include: pathlib.Path, tree: pathlib.Path) -> pathlib.Path:
    """One plugin, into ``outdir``, from the copy of the source main() put there."""
    out = outdir / f"libnvqir-{name}.so"
    cmd = [
        "g++", "-std=c++20", "-fPIC", "-shared", "-O2",
        f"-I{include}",
        f"-I{_python_include()}",
        f"-DCUQML_SIMULATOR_NAME={name}",
        f"-DCUQML_METHOD=\"{method}\"",
        f"-DCUQML_PRECISION=\"{precision}\"",
        str(outdir / SOURCE.name),
        "-o", str(out),
        f"-L{tree / 'lib'}", "-lnvqir", "-lcudaq-common",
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


def _sudo(tree: pathlib.Path, *cmd: str) -> None:
    """``cmd`` by ``sudo -n``, which never asks for a password, for a tree this user cannot
    write. Refused, the build stops, naming the tree and the command to run as a user who
    can write it."""
    try:
        done = subprocess.run(["sudo", "-n", *cmd], capture_output=True, text=True)
    except FileNotFoundError:
        why = "there is no sudo"
    else:
        if not done.returncode:
            return
        why = ("`sudo -n` was refused: "
               f"{done.stderr.strip() or f'it exited {done.returncode}'}")
    raise SystemExit(
        f"cuqml: cannot install its CUDA-Q targets into {tree}: this user cannot "
        f"write it, and {why}. CUDA-Q reads targets from its own tree alone. Run this "
        "after each install or upgrade of cuqml or CUDA-Q, as a user who can write "
        f"{tree}:\n  {sys.executable} {pathlib.Path(__file__).resolve()}"
    )


def install(tree: pathlib.Path, plugins: list[pathlib.Path], scratch: pathlib.Path,
            stamp: dict, locked: bool) -> None:
    """Into ``tree``: the plugins, the target files from ``scratch``, and then ``stamp``,
    with each of those six files as this install wrote it. The old stamp goes first, so
    that an install cut short reads as stale, and the new one last, so that it vouches only
    for what is already in place. Holding the tree's lock, ``locked``, it first removes the
    temporaries an install cut short left behind: no other install is under way."""
    used_sudo = False

    def sudo(*cmd: str) -> None:
        nonlocal used_sudo
        _sudo(tree, *cmd)
        used_sudo = True

    def copy(src: pathlib.Path, dst: pathlib.Path, mode: int) -> dict | None:
        # Written beside the destination, under a random name CUDA-Q does not read -- no
        # "nvqir-", no ".yml" -- then renamed over it, never written into: a process that
        # has the old plugin mapped keeps it. Where this user cannot write the tree, sudo
        # takes the same two steps. Whatever stops either, the temporary goes with it.
        # Returns the file as this install wrote it, taken from the temporary before the
        # rename, which keeps its size and mtime: the stamp then vouches for this install's
        # own files alone, and one another install renamed over it reads as changed.
        tmp = dst.parent / f".cuqml-{secrets.token_hex(8)}.tmp"
        try:
            try:
                with open(src, "rb") as data, open(tmp, "xb") as out:
                    shutil.copyfileobj(data, out)
                os.chmod(tmp, mode)
                wrote = _as_installed(tmp)
                os.replace(tmp, dst)
                return wrote
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        except PermissionError:
            pass
        try:
            sudo("install", "-m", f"{mode:o}", str(src), str(tmp))
            wrote = _as_installed(tmp)
            sudo("mv", "-f", str(tmp), str(dst))    # a rename, within the directory
            return wrote
        except BaseException:
            with contextlib.suppress(OSError):      # no sudo: then no temporary either
                subprocess.run(["sudo", "-n", "rm", "-f", str(tmp)], capture_output=True)
            raise

    def remove(path: pathlib.Path) -> bool:
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except PermissionError:
            sudo("rm", "-f", str(path))
        return True

    if locked:
        for left in [*(tree / "lib").glob(".cuqml-*.tmp"),
                     *(tree / "targets").glob(".cuqml-*.tmp")]:
            remove(left)
            print(f"  removed {left}, left by an install cut short")
    remove(tree / STAMP)
    wrote = {}
    for p in plugins:
        wrote[p.name] = copy(p, tree / "lib" / p.name, 0o755)
        print(f"  installed {p.name} -> {tree / 'lib'}")
    for yml in TARGET_YMLS:
        wrote[yml.name] = copy(scratch / yml.name, tree / "targets" / yml.name, 0o644)
        print(f"  installed {yml.name} -> {tree / 'targets'}")
    for name in STALE:
        if remove(tree / "lib" / name):
            print(f"  removed stale {name} from {tree / 'lib'}")
    stamp = dict(stamp, installed={path.name: wrote[path.name]
                                   for path in installed_files(tree)})
    (scratch / STAMP.name).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
    copy(scratch / STAMP.name, tree / STAMP, 0o644)
    print(f"  installed {STAMP.name} -> {tree / 'targets'}")
    if used_sudo:
        print(WITH_SUDO)


def report(tree: pathlib.Path | None) -> int:
    if tree is None:
        print(_no_tree())
        return 1
    print(f"CUDA-Q tree       : {tree}")
    if (tree / "include" / HEADER).is_file():
        headers = str(tree / "include")
    elif commit := _commit():
        fetched = (_fetched(commit) / ".complete").is_file()
        note = "" if fetched else "   <- fetched at the next build"
        headers = f"{_fetched(commit)}{note}"
    else:
        headers = "none"
    print(f"NVQIR headers     : {headers}")
    print(f"source            : {SOURCE} ({'present' if SOURCE.exists() else 'MISSING'})")
    print(f"g++               : {shutil.which('g++') or 'MISSING'}")
    print(f"python headers    : {_python_include()}")
    why = stale(tree)
    print(f"stamp             : {tree / STAMP} ({why or 'current'})")
    print()
    for path in installed_files(tree):
        print(f"  {'ok  ' if path.exists() else 'MISS'}  {path}")
    for name in STALE:
        so = tree / "lib" / name
        if so.exists():
            print(f"  STALE {so}  <- from an older build; re-run without --check")
    return 1 if why else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="report install state and exit without building")
    ap.add_argument("--locked", type=int, metavar="FD", help=argparse.SUPPRESS)
    args = ap.parse_args()

    tree = find_tree()
    if args.check:
        return report(tree)

    if tree is None:
        raise SystemExit(_no_tree())
    if args.locked is not None:
        # The import that runs this build holds the tree's lock on this descriptor, and
        # handed it down: flock on it returns at once, and the lock lasts while either lives.
        fcntl.flock(args.locked, fcntl.LOCK_EX)
        locked = True
    else:
        try:
            locked = _lock(tree) is not None     # held until this process exits
        except ImportError as error:
            raise SystemExit(str(error)) from None
    # What the targets are built from, read once, as the build starts: it compiles and
    # installs these bytes and stamps their hashes, so an edit made while it runs leaves
    # the targets stale rather than stamped as built from what they were not.
    inputs = {path.name: path.read_bytes() for path in INPUTS}
    stamp = _stamp(tree, inputs)
    if shutil.which("g++") is None:
        raise SystemExit("cuqml: g++ not found. The plugins are compiled with it: install "
                         "it, as `apt-get install g++` does.")
    if not (pathlib.Path(_python_include()) / "Python.h").is_file():
        raise SystemExit(f"cuqml: no Python.h under {_python_include()}. The plugins "
                         "compile against Python's headers: install them, as `apt-get "
                         "install python3-dev` does for the system's Python.")
    if not all(os.access(tree / part, os.W_OK | os.X_OK) for part in ("lib", "targets")):
        _sudo(tree, "true")    # refused, the build stops here, before any of its seconds

    print(f"building the cuqml NVQIR backend for {tree}")
    include = _headers(tree)
    with tempfile.TemporaryDirectory(prefix="cuqml-nvqir-") as tmp:
        scratch = pathlib.Path(tmp)
        for path in (SOURCE, *TARGET_YMLS):
            (scratch / path.name).write_bytes(inputs[path.name])
        with concurrent.futures.ThreadPoolExecutor(_jobs()) as pool:
            built = list(pool.map(lambda config: build_one(*config, scratch, include, tree),
                                  CONFIGS))
        print("installing")
        install(tree, built, scratch, stamp, locked)
    print("\ndone. Verify with:")
    print(f"  {sys.executable} {pathlib.Path(__file__).resolve()} --check")
    print("  python -c \"import cudaq; print([t.name for t in cudaq.get_targets()])\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
