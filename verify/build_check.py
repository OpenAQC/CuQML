#!/usr/bin/env python3
"""Does the CuTe backend actually build and run here, and do the CUDA-Q targets?

The kernels are JIT-compiled from ``cuqml/cute/csrc/*.cu`` at first use, so
``cute_available()`` returning True only means the toolchain *looks* present; the build
can still fail minutes later inside whatever touched it first. This forces the build up
front and runs one kernel, so a broken toolchain fails fast and says so.

``ops.py`` discovers the whole toolchain itself — a CUDA root that actually contains
``nvcc``, the CCCL headers ``cuda_fp16.h`` needs, a ``libcudart.so`` symlink for the
linker, ``-std=c++20`` because torch 2.12's headers require it, and a job count derived
from the host's memory rather than its core count, since an OOM-killed nvcc surfaces only
as ``Killed``. So this check needs no environment variables set, and running it from a
shell with none is the point.

The targets are built by ``import cuqml`` itself, through ``cuqml/cute/nvqir.py``, and eight
checks hold it to that, each import in a process of its own: current targets are left
alone, at a cost measured here; stale ones are rebuilt, every installed file replaced, the
line saying so ending "with sudo" exactly where this user cannot write the tree, and a new
process selects them; a target file replaced by a copy of itself, as an older build leaves
one, is rebuilt, the stamp's record of it saying why; an import that finds the tree locked
says it is waiting, and builds once when the lock is released; with cudaq imported first
they are rebuilt all the same, and the import is refused naming the order; so is every
later import of cuqml in that process, and in one whose build failed, after another process
has rebuilt them; and a tree this user cannot write, with no password-free sudo, is refused
naming the tree. Each check leaves the targets current, whatever happens in it, so the
scripts after this one are unaffected. The verdict says how many were judged: only the last
may go unjudged, where this user can write the tree.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import tempfile
import time

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("This check needs a CUDA GPU.")
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU SM {major}.{minor} | torch {torch.__version__}")

    from cuqml.cute.ops import cute_available
    print(f"cute_available() : {cute_available()}   <- probe only; the build is the real test")

    print("\nforcing the JIT build (first run compiles; later runs load from cache)...")
    t0 = time.time()
    try:
        from cuqml.cute.ops import _get_ext
        ext = _get_ext()
    except Exception as e:                                            # noqa: BLE001
        print(f"  BUILD FAILED: {type(e).__name__}: {str(e)[:400]}")
        raise SystemExit(1)
    print(f"  extension loaded in {time.time() - t0:.0f}s ({ext is not None})")

    print("\nrunning one CuTe kernel:")
    from cuqml.cute.ops import cute_expectation_z
    n = 8
    real = torch.zeros(1, 1 << n, device="cuda")
    imag = torch.zeros(1, 1 << n, device="cuda")
    real[:, 0] = 1.0                       # |0...0>, so <Z_0> must be exactly +1
    got = float(cute_expectation_z(real, imag, 0, n).item())
    torch.cuda.synchronize()
    print(f"  cute_expectation_z on |0..0> = {got:.6f} (expected 1.0)")

    ok = abs(got - 1.0) < 1e-6
    print("\nVERDICT:", "CuTe is usable here." if ok else
          "CuTe built but returned a wrong value — investigate before benchmarking.")
    if not ok:
        raise SystemExit(1)

    marks = check_targets()
    failed = sum(mark == "FAIL" for mark in marks.values())
    unjudged = [name for name, mark in marks.items() if mark == "n/a"]
    owed = [name for name in unjudged if name != UNWRITABLE]
    judged = f"{len(marks) - len(unjudged)} of {len(marks)} judged"
    if unjudged:
        judged += ", all but " + " and ".join('"' + name + '"' for name in unjudged)
    print("\nVERDICT:", f"{failed} check(s) of the targets FAILED; {judged}." if failed else
          f'{judged}; only "{UNWRITABLE}" may go unjudged.' if owed else
          f"the targets are built when they are stale, and only then; {judged}.")
    if failed or owed:
        raise SystemExit(1)


#: What ``import cuqml`` prints on stderr when it builds the targets, and when it is done.
BUILDING, INSTALLED = "cuqml: building", "cuqml: installed"

#: The one check of the targets that may go unjudged: where this user can write the tree,
#: as root can, nothing asks for sudo, so there is nothing to refuse.
UNWRITABLE = "unwritable, no sudo: refused"

#: The four builds, as ``cudaq.set_target`` selects them.
BUILDS = [(target, option) for target in ("cuqml", "cuqml-tensornet")
          for option in ("fp32", "fp64")]

#: A process that imports cuqml, and then times the targets' check alone, warm.
TIMED = """
import json, statistics, time
start = time.perf_counter()
import cuqml
imported = time.perf_counter() - start
from cuqml.cute import nvqir
times = []
for _ in range(100):
    start = time.perf_counter()
    nvqir.ensure()
    times.append(time.perf_counter() - start)
print(json.dumps({"import": imported, "check": statistics.median(times)}))
"""

#: A process that selects each build, and prints the simulators CUDA-Q loaded for them.
SELECT = f"""
import json
import cuqml
import cudaq
loaded = []
for target, option in {BUILDS!r}:
    cudaq.set_target(target, option=option)
    loaded.append(cudaq.get_target().simulator)
print(json.dumps(loaded))
"""

#: A process that imports cudaq, then cuqml twice and cuqml._bridge, as the plugin does,
#: and prints what came of each import.
AGAIN = """
import json
import cudaq
said = []
for name in ("cuqml", "cuqml", "cuqml._bridge"):
    try:
        __import__(name)
        said.append("imported")
    except ImportError as error:
        said.append("refused" if "import cuqml before cudaq" in str(error)
                    else " ".join(str(error).split())[:200])
print(json.dumps(said))
"""

#: A process that imports cudaq, then cuqml, whose build fails, a g++ that exits 1 being
#: first on its $PATH; then has a new process rebuild the targets, with ``path`` for $PATH,
#: and imports cuqml again. It prints what came of each import, and what the rebuild said.
FAILED = """
import json, os, subprocess, sys
import cudaq
said = []
def attempt():
    try:
        import cuqml
        said.append("imported")
    except ImportError as error:
        said.append(" ".join(str(error).split()))
attempt()
said.append(subprocess.run([sys.executable, "-c", "import cuqml"], capture_output=True,
                           text=True, env=dict(os.environ, PATH={path!r})).stderr)
attempt()
print(json.dumps(said))
"""


class NotJudged(Exception):
    """A check that cannot be made here; its message says why."""


def check_targets() -> dict[str, str]:
    """The eight checks of the targets, each import in a process of its own, and each one's
    mark: "ok", "FAIL" or "n/a", not judged. The targets are current on entry, since this
    process imported cuqml, and each check leaves them so, whatever happens in it."""
    from cuqml.cute import nvqir

    tree = nvqir.find_tree()
    print(f"\nthe CUDA-Q targets in {tree}, each import in a process of its own:")
    marks = {}
    with tempfile.TemporaryDirectory(prefix="cuqml-build-check-") as scratch:
        scratch = pathlib.Path(scratch)
        for name, check in (("current: nothing rebuilt", check_current),
                            ("stale: rebuilt", check_stale),
                            ("replaced: rebuilt", check_replaced),
                            ("locked: waited, built only if stale", check_wait),
                            ("cudaq first: rebuilt, then refused", check_cudaq_first),
                            ("cudaq first: every later import refused", check_again),
                            ("cudaq first, build failed: still refused", check_failed_build),
                            (UNWRITABLE, check_unwritable)):
            original = (tree / nvqir.STAMP).read_bytes()
            mark = "FAIL"
            try:
                ok, detail = check(nvqir, tree, scratch)
                mark = "ok" if ok else "FAIL"
            except NotJudged as reason:
                mark, detail = "n/a", f"not judged: {reason}"
            except Exception as e:                                    # noqa: BLE001
                detail = " ".join(str(e).split())[:300]
            finally:
                left = restore(nvqir, tree, original, scratch)
            if left is not None:
                mark, detail = "FAIL", f"{detail}; and the targets are left stale: {left}"
            marks[name] = mark
            print(f"  {mark:<4}  {name:<40} {detail}")
    return marks


def run(code: str, scratch: pathlib.Path,
        path: str | None = None) -> subprocess.CompletedProcess:
    """``code`` in a new process, run from ``scratch`` so that it imports the cuqml this
    one does rather than a checkout's, with ``path`` for $PATH where given."""
    env = None if path is None else dict(os.environ, PATH=path)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=scratch, env=env)


def said(done: subprocess.CompletedProcess) -> str:
    return " ".join(done.stderr.strip().splitlines()[-1:])[:300] or f"exit {done.returncode}"


def put(path: pathlib.Path, data: bytes, scratch: pathlib.Path) -> None:
    """``data`` over ``path``, in the CUDA-Q tree, as the install puts a file there: written
    beside it under a random name and renamed over it, by ``sudo -n`` where this user
    cannot write there. Whatever stops either, the temporary goes with it."""
    tmp = path.parent / f".cuqml-check-{secrets.token_hex(8)}.tmp"
    try:
        try:
            with open(tmp, "xb") as out:
                out.write(data)
            os.replace(tmp, path)
            return
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    except PermissionError:
        pass
    src = scratch / path.name
    src.write_bytes(data)
    try:
        for cmd in (["install", "-m", "644", str(src), str(tmp)],
                    ["mv", "-f", str(tmp), str(path)]):
            try:
                done = subprocess.run(["sudo", "-n", *cmd], capture_output=True, text=True)
            except FileNotFoundError:
                raise NotJudged(f"this user cannot write {path}, and there is no "
                                "sudo") from None
            if done.returncode:
                raise NotJudged(f"this user cannot write {path}, and `sudo -n` was refused: "
                                f"{done.stderr.strip()}")
    except BaseException:
        with contextlib.suppress(OSError):          # no sudo: then no temporary either
            subprocess.run(["sudo", "-n", "rm", "-f", str(tmp)], capture_output=True)
        raise


def make_stale(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> None:
    """Stamp the targets as built from another nvqir_cuqml.cpp than the one installed."""
    stamp = json.loads((tree / nvqir.STAMP).read_text())
    stamp["inputs"][nvqir.SOURCE.name] = "0" * 64
    put(tree / nvqir.STAMP, (json.dumps(stamp, indent=2, sort_keys=True) + "\n").encode(),
        scratch)
    if nvqir.stale(tree) is None:
        raise RuntimeError("the stamp, made stale, still reads as current")


def restore(nvqir, tree: pathlib.Path, original: bytes, scratch: pathlib.Path) -> str | None:
    """Leave the targets current: the stamp put back where only it was changed, else rebuilt
    by an import in a new process. None where they are current after; else why not."""
    if nvqir.stale(tree) is None:
        return None
    put(tree / nvqir.STAMP, original, scratch)
    if nvqir.stale(tree) is None:
        return None
    run("import cuqml", scratch)
    return nvqir.stale(tree)


def check_current(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(a) The targets current: ``import cuqml`` builds nothing, says nothing of a build and
    leaves the stamp as it was. What the check costs is timed against the import itself."""
    stamp = tree / nvqir.STAMP
    before = stamp.read_bytes(), stamp.stat().st_mtime_ns
    done = run(TIMED, scratch)
    if done.returncode:
        return False, said(done)
    cost = json.loads(done.stdout.splitlines()[-1])
    quiet = BUILDING not in done.stderr
    kept = (stamp.read_bytes(), stamp.stat().st_mtime_ns) == before
    return quiet and kept, (
        f"{'no build line' if quiet else 'it BUILT'}, the stamp "
        f"{'unchanged' if kept else 'CHANGED'}; the check costs {cost['check'] * 1e3:.2f} ms "
        f"of a {cost['import']:.2f} s import")


def identity(path: pathlib.Path) -> tuple[int, int]:
    """Which file ``path`` is, and when it was last written: a file replaced or rewritten
    differs in one or the other."""
    st = path.stat()
    return st.st_ino, st.st_mtime_ns


def writable(tree: pathlib.Path) -> bool:
    """Whether this user can write the directories the install writes, as the build asks."""
    return all(os.access(tree / part, os.W_OK | os.X_OK) for part in ("lib", "targets"))


def check_stale(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(b) A stale stamp: ``import cuqml`` rebuilds, says so, replaces all six installed
    files and leaves the stamp current; the line saying it is done ends "with sudo" exactly
    where this user cannot write lib/ or targets/; a new process then selects every build
    of both targets."""
    make_stale(nvqir, tree, scratch)
    before = {path: identity(path) for path in nvqir.installed_files(tree)}
    done = run("import cuqml", scratch)
    if done.returncode:
        return False, said(done)
    building = re.search(rf"^{BUILDING} .*\((.*)\)$", done.stderr, re.M)
    installed = re.search(rf"^{INSTALLED} .* in ([0-9.]+ s(?: with sudo)?)$", done.stderr,
                          re.M)
    with_sudo = installed is not None and installed[1].endswith(" with sudo")
    needs_sudo = not writable(tree)
    kept = [path.name for path, was in before.items() if identity(path) == was]
    why = nvqir.stale(tree)
    selected = run(SELECT, scratch)
    loaded = json.loads(selected.stdout.splitlines()[-1]) if selected.returncode == 0 else []
    ok = (building is not None and installed is not None and with_sudo == needs_sudo
          and not kept and why is None and loaded == [name for *_, name in nvqir.CONFIGS])
    return ok, (
        (f"rebuilt, saying why ({building[1]}) and when done ({installed[1]})"
         if building and installed else "NO line saying it built")
        + ("; this user cannot write lib/ or targets/" if needs_sudo else
           "; this user can write lib/ and targets/")
        + ("" if with_sudo == needs_sudo else
           f", and the line {'SAYS' if with_sudo else 'does NOT say'} \"with sudo\"")
        + (f"; all {len(before)} installed files replaced" if not kept else
           f"; NOT replaced: {', '.join(kept)}")
        + f"; the stamp {'current' if why is None else why}; a new process loaded "
        + (", ".join(loaded) if selected.returncode == 0 else said(selected)))


def check_replaced(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(c) An installed target file replaced by a copy of itself, as an older build leaves
    one -- the same bytes, a new inode and mtime -- and the stamp untouched: the stamp's
    record of it reads as changed since the last build, and ``import cuqml`` rebuilds,
    giving that reason, and leaves the stamp current."""
    yml = tree / "targets" / "cuqml.yml"
    put(yml, yml.read_bytes(), scratch)
    want = f"{yml.name} changed since the last build"
    why = nvqir.stale(tree)
    done = run("import cuqml", scratch)
    building = re.search(rf"^{BUILDING} .*\((.*)\)$", done.stderr, re.M)
    after = nvqir.stale(tree)
    ok = (why == want and done.returncode == 0 and building is not None
          and building[1] == want and after is None)
    return ok, (
        f"stale(): {why or 'CURRENT'}; "
        + (f"rebuilt, saying why ({building[1]})" if building else
           f"NO line saying it built: {said(done)}")
        + f"; the stamp {'current' if after is None else after}")


def check_wait(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(d) Another build under way, which this process stands for by holding the tree's
    lock: ``import cuqml`` on a stale stamp says it is waiting for it. Released with the
    targets still stale, it builds once and leaves the stamp current. Released with them
    made current meanwhile, as the other build would leave them, it builds nothing: it
    looks again once it holds the lock."""
    waiting = f"cuqml: waiting for another build of the targets in {tree}"

    def waits(meanwhile) -> tuple[bool, int, int, str | None]:
        make_stale(nvqir, tree, scratch)
        held = os.open(tree / "targets", os.O_RDONLY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX)
            importing = subprocess.Popen([sys.executable, "-c", "import cuqml"],
                                         cwd=scratch, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, text=True)
            lines = []
            for line in importing.stderr:      # until it says it is waiting, or ends
                lines.append(line)
                if line.rstrip("\n") == waiting:
                    break
            meanwhile()
        finally:
            os.close(held)
        waited = lines[-1:] == [waiting + "\n"]
        stderr = "".join(lines) + importing.communicate()[1]
        builds = len(re.findall(rf"^{BUILDING} ", stderr, re.M))
        return waited, importing.returncode, builds, nvqir.stale(tree)

    def told(waited: bool, code: int, builds: int, why: str | None) -> str:
        return (f"{'said it was waiting' if waited else 'NEVER said it was waiting'}, then "
                f"{builds} build(s), exit {code}, the stamp {'current' if why is None else why}")

    first = waits(lambda: None)
    current = (tree / nvqir.STAMP).read_bytes()
    second = waits(lambda: put(tree / nvqir.STAMP, current, scratch))
    ok = (first[0] and first[1] == 0 and first[2] == 1 and first[3] is None
          and second[0] and second[1] == 0 and second[2] == 0 and second[3] is None)
    return ok, (f"released stale: {told(*first)}; released current: {told(*second)}")


def check_cudaq_first(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(e) A stale stamp, and cudaq imported before cuqml: the targets are installed all the
    same, and the import refused naming the order, since CUDA-Q read the old ones."""
    make_stale(nvqir, tree, scratch)
    done = run("import cudaq\nimport cuqml", scratch)
    refused = (done.returncode != 0 and "ImportError" in done.stderr
               and "import cuqml before cudaq" in done.stderr)
    why = nvqir.stale(tree)
    return refused and why is None, (
        f"{'ImportError naming the order' if refused else 'NOT refused: ' + said(done)}; "
        f"the stamp {'current' if why is None else why}")


def check_again(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(f) As (e), and then cuqml imported again in the same process, and cuqml._bridge, as
    the plugin imports it: each refused naming the order, as the first was, though the
    targets are current by then, and with one build between them."""
    make_stale(nvqir, tree, scratch)
    done = run(AGAIN, scratch)
    if done.returncode:
        return False, said(done)
    imports = json.loads(done.stdout.splitlines()[-1])
    builds = len(re.findall(rf"^{BUILDING} ", done.stderr, re.M))
    why = nvqir.stale(tree)
    return imports == ["refused"] * 3 and builds == 1 and why is None, (
        f"cuqml, cuqml again, cuqml._bridge: {', '.join(imports)}; {builds} build(s); "
        f"the stamp {'current' if why is None else why}")


def failing(name: str, scratch: pathlib.Path) -> str:
    """$PATH with a ``name`` that exits 1 first on it."""
    fake = scratch / f"failing-{name}" / name
    fake.parent.mkdir(exist_ok=True)
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    return f"{fake.parent}{os.pathsep}{os.environ['PATH']}"


def check_failed_build(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(g) As (e), but the build fails, a g++ that exits 1 being first on $PATH: the import
    raises the build's own error. A new process then rebuilds the targets, with $PATH as
    it was, and the first process's next import of cuqml, which finds them current, is
    refused naming the order all the same."""
    make_stale(nvqir, tree, scratch)
    done = run(FAILED.format(path=os.environ["PATH"]), scratch, path=failing("g++", scratch))
    if done.returncode:
        return False, said(done)
    first, rebuilt, again = json.loads(done.stdout.splitlines()[-1])
    failed = "g++ exited 1" in first and "import cuqml before cudaq" not in first
    builds = len(re.findall(rf"^{BUILDING} ", rebuilt, re.M))
    refused = "import cuqml before cudaq" in again
    why = nvqir.stale(tree)
    return failed and builds == 1 and refused and why is None, (
        ("the build's own error (g++ exited 1)" if failed else
         f"NOT the build's error: {first[:150]}")
        + f"; a new process: {builds} build(s); the import again: "
        + ("refused naming the order" if refused else f"NOT refused: {again[:150]}")
        + f"; the stamp {'current' if why is None else why}")


def check_unwritable(nvqir, tree: pathlib.Path, scratch: pathlib.Path) -> tuple[bool, str]:
    """(h) A tree this user cannot write, and no password-free sudo, provoked by a ``sudo``
    that refuses everything, first on $PATH: the import refused naming the tree and the
    command that installs the targets. Where this user can write the tree, as root can,
    nothing asks for sudo, so there is nothing to refuse."""
    if writable(tree):
        raise NotJudged(f"this user, uid {os.geteuid()}, can write {tree}, so no sudo is "
                        "asked for")
    make_stale(nvqir, tree, scratch)
    done = run("import cuqml", scratch, path=failing("sudo", scratch))
    command = f"{sys.executable} {pathlib.Path(nvqir.__file__).resolve()}"
    named = (done.returncode != 0 and "ImportError" in done.stderr
             and str(tree) in done.stderr and command in done.stderr)
    return named, (f"ImportError naming {tree} and `{command}`" if named else
                   f"NOT refused by name: {said(done)}")


if __name__ == "__main__":
    main()
