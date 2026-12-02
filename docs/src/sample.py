"""The one run behind cuqml-beside-cudaq.md: every number, message and code sample on it.

    python3 sample.py

One process, one GPU. It prints as it goes and writes run.json beside itself after every
cell, so a run that stops early leaves a record that says so. A cell is a `with cell(...)`
block at column 0, and a kernel is module-level, in the first cell that needs it. Exits
non-zero if any record is not ok.
"""
import ast
import collections
import contextlib
import hashlib
import importlib.metadata
import inspect
import io
import itertools
import json
import pathlib
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback

import cuqml  # before cudaq: `ref-import-order` is the other order
import cudaq
import numpy as np
import torch

SEED, SHOTS = 20261113, 4000
HERE = pathlib.Path(__file__).resolve()
CHECKOUT = pathlib.Path(cuqml.__file__).resolve().parents[1]
SOURCE = HERE.read_bytes()    # read once: the lines the cells show are the lines the stamp hashes
LINES = SOURCE.decode().splitlines()
RUN = {"schema": 1, "complete": False, "stamp": {}, "cells": []}
CONFIGS = {"cuqml-fp32": ("cuqml", "fp32"), "cuqml-fp64": ("cuqml", "fp64"),
           "tn-fp32": ("cuqml-tensornet", "fp32"), "tn-fp64": ("cuqml-tensornet", "fp64")}
DTYPE = {"fp32": torch.float32, "fp64": torch.float64}
_ON = []                      # the CUDA-Q target the open cell last took reference values on
_MET = []                     # each refusal a table named by an id: that id, and what was raised


class _Tee(io.StringIO):
    """What a cell prints, kept as well as shown."""

    def write(self, text):
        sys.__stdout__.write(text)
        return super().write(text)


def _save():
    (HERE.parent / "run.json").write_text(json.dumps(RUN, indent=1) + "\n")


def _note(id, kind, ok, **more):
    RUN["cells"][-1]["records"].append({"id": id, "kind": kind, "ok": bool(ok), **more})


def _failed():
    return [record["id"] for entry in RUN["cells"] for record in entry["records"]
            if not record["ok"]]


def _say(mark, id, text):
    """One line about a record -- unless the cell's output is a table, which holds it."""
    if not RUN["cells"][-1]["table"]:
        print(f"{mark:<4} {id}: {text}")


def _raised(error):
    """An exception as a record holds it: its type as an `except` clause can name it -- a
    builtin by its name, any other by its module and name, then the first builtin it derives
    from -- its text on one line, and whether that names cuqml."""
    kind, message = type(error), " ".join(str(error).split())
    name = kind.__name__
    if kind.__module__ != "builtins":
        builtin = next(base for base in kind.__mro__ if base.__module__ == "builtins")
        name = f"{kind.__module__}.{kind.__qualname__} ({builtin.__name__})"
    return {"exception": name, "message": message, "names_cuqml": "cuqml" in message}


def _attempt(call):
    """What `call` returned, and what it raised as a record holds it; one of them is None."""
    try:
        return call(), None
    except Exception as error:  # noqa: BLE001 -- whatever is raised is what is shown
        return None, _raised(error)


def _shown(raised):
    return (f"{raised['exception']}{', names cuqml' * raised['names_cuqml']}: "
            f"{raised['message']}")


def _values(result):
    """A result as an array: a tensor off the GPU, a cudaq.State's amplitudes, a list."""
    if isinstance(result, torch.Tensor):
        return torch.as_tensor(result).detach().cpu().numpy()
    if isinstance(result, (list, tuple)):
        return np.array([_values(item) for item in result])
    return np.asarray(result)


def _defined(script, name):
    """The top-level statement of that script of verify/ which defines `name`."""
    for node in ast.parse((CHECKOUT / "verify" / script).read_text()).body:
        targets = [node] if isinstance(node, ast.FunctionDef) else getattr(node, "targets", [])
        if name in [getattr(target, "name", getattr(target, "id", None)) for target in targets]:
            return node
    raise LookupError(f"sample.py: verify/{script} defines no {name!r} at its top level")


@contextlib.contextmanager
def cell(name, table=False):
    """Open a cell: its lines of this file, what they print and the records they make. An
    exception nothing expected ends the cell as a failed record, and the run goes on."""
    at = next(k for k, line in enumerate(LINES) if line.startswith(f'with cell("{name}"'))
    body = itertools.takewhile(lambda line: not line.strip() or line[0] == " ", LINES[at + 1:])
    lines = textwrap.dedent("\n".join(body)).strip().splitlines()
    entry = {"name": name, "table": table, "stdout": "", "seconds": 0.0, "records": [],
             "source": "\n".join(([] if RUN["cells"] else LINES[:at]) + lines) + "\n"}
    RUN["cells"].append(entry)
    _ON.clear()
    shown, began = _Tee(), time.perf_counter()
    try:
        with contextlib.redirect_stdout(shown):
            yield
    except Exception as error:  # noqa: BLE001 -- whatever it is: the cell ends, not the run
        traceback.print_exc()
        _note(f"cell-{name}", "tripwire", False, **_raised(error))
    entry["stdout"], entry["seconds"] = shown.getvalue(), round(time.perf_counter() - began, 2)
    sys.__stdout__.flush()
    _save()


def use(target, option=None):
    """Select a target, then seed it, in that order: `prb-seed-before-target` is the other."""
    cudaq.set_target(target, **({"option": option} if option else {}))
    cudaq.set_random_seed(SEED)
    if not target.startswith("cuqml"):
        _ON[:] = [f"{target} {option or ''}".strip()]


@contextlib.contextmanager
def reference(target, option=None):
    """A `with` block on a CUDA-Q target of its own, seeded, where reference values are
    taken; afterwards the cuqml target it found is selected again."""
    found = cudaq.get_target()
    use(target, option)
    try:
        yield
    finally:
        use(found.name, found.get_precision().name)


def bar(script, name, key=None):
    """A bar of agreement, read with ast from a constant of that script of verify/ in the
    checkout and returned with where it was read. This file types no tolerance."""
    value = ast.literal_eval(_defined(script, name).value)
    where = f"verify/{script} {name}"
    return (value, where) if key is None else (value[key], f"{where}[{key!r}]")


def drawn(exact, shots):
    """The bar for a mean of `shots` draws of +1 or -1 around CUDA-Q's `exact` value, computed
    by verify/tensornet.py's own `_within`."""
    scope = {"np": np}
    exec(compile(ast.Module([_defined("tensornet.py", "_within")], []), "_within", "exec"),
         scope)
    limits = [scope["_within"](np.zeros(shots), value)[1] for value in np.ravel(exact)]
    return np.reshape(limits, np.shape(exact)), "verify/tensornet.py _within"


def check(id, what, got, ref, bar=None, against=None):
    """Compare `got` with `ref`, the answer in the same run of the CUDA-Q target the cell last
    took reference values on, or of what `against` names: equal where `bar` is None, otherwise
    within `bar` -- one bar, or a list of them, one for each of `got`'s parts. A `ref` that is
    itself inside the bar fails: there a wrong answer would pass on its size."""
    if not (against or _ON):
        raise LookupError(f"sample.py: {id} compares with a reference, and names none")
    record = {"what": what, "reference": against or _ON[0]}
    if bar is None:
        ok = got == ref
        text = ("holds" if ref is True else "equal") if ok else f"{got!r} is not {ref!r}"
    else:
        mine, theirs = _values(got), _values(ref)
        if mine.shape != theirs.shape:
            raise ValueError(f"sample.py: {id} compares shapes {mine.shape}, {theirs.shape}")
        if isinstance(bar, list):
            edge = (slice(None),) + (None,) * (mine.ndim - 1)
            bar = np.array([limit for limit, _ in bar])[edge], "; ".join(w for _, w in bar)
        difference, limits = np.broadcast_arrays(np.abs(mine - theirs), bar[0])
        worst, largest = np.argmax(difference / limits), float(np.abs(theirs).max())
        record.update(difference=float(difference.flat[worst]), bar=float(limits.flat[worst]),
                      bar_source=bar[1])
        ok = record["difference"] <= record["bar"] and largest > limits.max()
        text = (f"{record['difference']:.1e} {'<=' if ok else '>'} {record['bar']:.0e}"
                if largest > limits.max() else
                f"decides nothing: CUDA-Q's largest value, {largest:.1e}, is inside the bar")
    _note(id, "check", ok, **record)
    _say("ok" if ok else "FAIL", id, f"{what}: {text}" + (f" ({bar[1]})" if bar else ""))
    return text if ok else f"FAIL {text}"


def tripwire(id, what, holds):
    """State a fact of this run that CUDA-Q has no say in -- the page's own entries, torch's
    behaviour, cuqml against itself -- and fail the run if it does not hold."""
    _note(id, "tripwire", holds, what=what)
    _say("ok" if holds else "FAIL", id, what)


def refused(error, id):
    """A table's cell for a call that raised where the refusal `id` is expected: that id. What
    was raised is kept, and the last cell fails unless it is what the record of that id holds.
    An error raised where none is expected, or one whose text does not name cuqml, is raised
    again."""
    if id is None or "cuqml" not in str(error):
        raise error
    _MET.append((id, _raised(error)))
    return f"refused: `{id}`"


def said(call):
    """The text of the exception `call` raises, on one line; None if it raises nothing."""
    return (_attempt(call)[1] or {}).get("message")


def refuse(id, call, says=()):
    """Make a call that must be refused, and show the exception's type, whether its text
    names cuqml, and the text. Fails if nothing is raised or a phrase of `says` is missing."""
    _, raised = _attempt(call)
    missing = [phrase for phrase in says if phrase not in raised["message"]] if raised else []
    ok = bool(raised) and not missing
    _note(id, "refusal", ok, **(raised or {"what": "nothing was raised"}))
    _say("ok" if ok else "FAIL", id, (_shown(raised) if raised else "nothing was raised")
         + (f" [does not say {missing}]" if missing else ""))


def probe(id, call):
    """Make a call whose outcome is not known ahead, and show it: what was raised, as
    `refuse` shows it, or what came back -- in the call's own words where it returns a
    sentence. Never fails."""
    came, raised = _attempt(call)
    what = (f"raised {_shown(raised)}" if raised else
            f"no error; {came if isinstance(came, str) else 'returned ' + describe(came)}")
    _note(id, "probe", True, **(raised or {"what": what}))
    _say("", id, what)


def child(id, source, must=None):
    """Run `source` from a file of its own in a fresh interpreter and return its stdout. Under
    an `id`, show how it ended, with the last line of stderr if it failed; `must` is phrases
    that line must hold, as the last line of a Python exception: a child ended by a signal
    fails it. With no `id` the child is no record of its own, and has to end with status 0."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "child.py")
        path.write_text(textwrap.dedent(source))
        done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    last = (done.stderr.strip().splitlines() or [""])[-1]
    ended = (f"signal {signal.Signals(-done.returncode).name}" if done.returncode < 0
             else f"exit status {done.returncode}")
    if id is None and done.returncode:
        raise RuntimeError(f"sample.py: a child that had to end with status 0 ended with "
                           f"{ended}; stderr ends: {last}")
    if id is None:
        return done.stdout
    kind, _, text = last.partition(": ")
    raised = ({"exception": kind, "message": text, "names_cuqml": "cuqml" in text}
              if done.returncode > 0 and kind.replace(".", "").isidentifier() else {})
    ok = must is None or (bool(raised) and all(phrase in text for phrase in must))
    _note(id, "child", ok, what=ended, **raised)
    _say("" if must is None else "ok" if ok else "FAIL", id,
         ended + (f"; stderr ends: {last}" if done.returncode else ""))
    return done.stdout


def describe(value):
    """What a call returned, in a few words: its type, and a tensor's shape, dtype, device
    and whether it requires grad."""
    if isinstance(value, torch.Tensor):
        text = (f"{type(value).__name__} {tuple(value.shape)} {str(value.dtype)[6:]} on "
                f"{value.device.type}" + ", requires grad" * value.requires_grad)
        return text + (f", {value.item():.6g}" if value.dim() == 0 else "")
    if isinstance(value, np.ndarray):
        return f"ndarray {value.shape} {value.dtype}"
    if isinstance(value, (list, tuple)) and value:
        return f"{type(value).__name__} of {len(value)} {type(value[0]).__name__}"
    if isinstance(value, (float, complex)):
        return f"{type(value).__name__} {value:.6g}"
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    return type(value).__name__


VALUE = {"cuqml-fp32": bar("equivalence.py", "TOL"), "cuqml-fp64": bar("fp64.py", "TOL"),
         "tn-fp32": bar("tensornet.py", "BAR", "fp32"),
         "tn-fp64": bar("tensornet.py", "BAR", "fp64")}
GRADIENT = bar("gradients.py", "TOL")

with cell("helpers", table=True):
    print("| helper | what it does |\n|---|---|")
    for name, helper in list(globals().items()):
        if inspect.isfunction(helper) and helper.__module__ == __name__ and name[0] != "_":
            print(f"| `{name}{inspect.signature(helper)}` | "
                  f"{' '.join(inspect.getdoc(helper).split())} |")

with cell("stamp", table=True):
    def git(*arguments):
        """What a read-only git command prints in the checkout cuqml was imported from."""
        try:
            return subprocess.run(["git", "-C", str(CHECKOUT), *arguments], check=True,
                                  capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            sys.exit("sample.py: the run is stamped with the commit of the checkout cuqml was "
                     f"imported from, and `git {arguments[0]}` could not read it "
                     f"({type(error).__name__}); nothing after this would be true of a commit")

    def checked_out():
        """The checkout's commit, and its tracked files that differ from that commit."""
        tracked = ("cuqml", "verify", "benchmarks", "README.md")
        return {"commit": git("rev-parse", "HEAD").strip(),
                "dirty": [line[3:] for line in git("status", "--porcelain",
                                                   "--untracked-files=no", "--", *tracked)
                          .splitlines()]}

    free, total = (amount / 1e9 for amount in torch.cuda.mem_get_info())
    RUN["stamp"] = {
        **checked_out(), "script_sha256": hashlib.sha256(SOURCE).hexdigest(),
        "cuqml": importlib.metadata.version("cuqml"), "cudaq": cudaq.__version__,
        "torch": torch.__version__,
        "gpu": f"{torch.cuda.get_device_name(0)}, {free:.1f} of its {total:.1f} GB free as the "
               "run began"}
    print("| | this run |\n|---|---|")
    for key, value in RUN["stamp"].items():
        print(f"| {key} | `{value or 'nothing'}` |")

with cell("example"):
    @cudaq.kernel
    def block(theta: list[float]):
        q = cudaq.qvector(4)
        for i in range(4):
            ry(theta[i], q[i])                        # four inputs
        for depth in range(2):
            for i in range(3):
                x.ctrl(q[i], q[i + 1])
            for i in range(4):
                rx(theta[4 + 4 * depth + i], q[i])    # then two layers of four weights

    @cudaq.kernel
    def encode(xs: list[float], w: list[float], scale: float):
        q = cudaq.qvector(4)
        for i in range(4):
            ry(scale * xs[i], q[i])                   # angles computed from the arguments
        for i in range(3):
            x.ctrl(q[i], q[i + 1])
        for i in range(4):
            rz(2.0 * w[i], q[i])
            ry(np.sin(w[i]) * xs[i], q[i])

    @cudaq.kernel
    def flag() -> bool:                               # a kernel that returns, as cudaq.run takes
        q = cudaq.qubit()
        x(q)
        return mz(q)

    def energy(theta):                                # <H> at one row, as cudaq.gradients takes
        return cudaq.observe(block, H, theta).expectation()

    H = (cudaq.spin.z(0) * cudaq.spin.z(1) + 0.5 * cudaq.spin.x(2)
         - 0.25 * cudaq.spin.y(1) * cudaq.spin.y(3))
    OBS = [cudaq.spin.z(k) for k in range(4)]
    torch.manual_seed(SEED)
    X = 2 * torch.rand(8, 12, device="cuda") - 1      # eight rows of twelve angles
    ROWS = X.double().tolist()                        # the same rows, as cudaq.observe takes them
    BITS = [[np.pi * (k >> i & 1) for i in range(4)] + [0.0] * 8 for k in (1, 2, 5, 11)]
    XB = torch.tensor(BITS, device="cuda")            # four rows of `block` with one outcome each
    print("X:", describe(X), "| XB:", describe(XB))

with cell("surface"):
    print("dir(cuqml):", dir(cuqml))
    tripwire("chk-surface-names", "the public names are the four this page has an entry for",
             dir(cuqml) == ["TorchLayer", "get_state_batch", "observe_batch", "sample_batch"])
    for name in dir(cuqml):
        print(f"cuqml.{name}{inspect.signature(getattr(cuqml, name))}")
    print(f"cuqml.TorchLayer.forward{inspect.signature(cuqml.TorchLayer.forward)}")
    for call in (cuqml.observe_batch, cudaq.observe):
        default = inspect.signature(call).parameters["shots_count"].default
        print(f"shots_count={default} is the default of {call.__module__.split('.')[0]}."
              f"{call.__name__}")
    refuse("ref-absent-name", lambda: cuqml.run_batch, ("cuqml",))
    print("importlib.metadata.version('cuqml'):", importlib.metadata.version("cuqml"))
    accessors = {}
    for target in ("cuqml", "cuqml-tensornet"):
        use(target)
        for result in (cuqml.get_state_batch(block, X), cuqml.sample_batch(block, X)):
            accessors[type(result).__name__] = sorted(
                name for name, member in vars(type(result)).items()
                if callable(member) and name[0] != "_")
            print(f"on {target}: {type(result).__name__} adds",
                  accessors[type(result).__name__])
    state, outcomes = ["amplitude", "amplitudes", "to_numpy"], [
        "count", "expectation", "get_marginal_counts", "most_probable"]
    tripwire("chk-surface-accessors", "the accessors found are the ones the entries cover",
             accessors == {"BatchState": state, "BatchSampleResult": outcomes,
                           "BatchNetworkState": state})
    layer = cuqml.TorchLayer(block, (2, 4), OBS)
    print("a layer holds:", [name for name in vars(layer) if name[0] != "_"],
          "and the parameters", [name for name, _ in layer.named_parameters()])

with cell("targets", table=True):
    print("| `cudaq.set_target(...)` | name | simulator | precision | `observe_batch` | "
          "`get_state_batch` | `sample_batch` | `TorchLayer` |\n" + "|---" * 8 + "|")
    for target, option in (("cuqml", None), ("cuqml", "fp64"), ("cuqml-tensornet", None),
                           ("cuqml-tensornet", "fp64")):
        use(target, option)
        active = cudaq.get_target()
        rows = X.to(DTYPE[active.get_precision().name])
        layer = cuqml.TorchLayer(block, (2, 4), OBS).to(rows)
        results = [cuqml.observe_batch(block, H, rows), cuqml.get_state_batch(block, rows),
                   cuqml.sample_batch(block, rows), layer(rows[:, :4])]
        print(f'| `"{target}"' + (f', option="{option}"` | ' if option else "` | ")
              + " | ".join([active.name, active.simulator, active.get_precision().name]
                           + [describe(result) for result in results]) + " |")

with cell("imports"):
    OPTIMISER = "torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])"
    child("ref-import-order", f"import cudaq, torch; import cuqml; {OPTIMISER}", ("cuqml",))
    child("ref-import-unseen", f"import cudaq; import cuqml; import torch; {OPTIMISER}",
          ("cuqml",))
    print("cuqml first, the order that works, builds", child(
        None, f"import cuqml; import cudaq, torch; print(type({OPTIMISER}).__name__)").strip())
    print("this script's own:", "; ".join(
        line.split("  #")[0] for line in LINES if line.startswith("import ")
        and line.split()[1].split(".")[0] not in sys.stdlib_module_names))
    PLAIN = """
        import cudaq                                         # cuqml is never imported

        @cudaq.kernel
        def pair(theta: float):
            q = cudaq.qvector(2)
            ry(theta, q[0])
            x.ctrl(q[0], q[1])

        for target in ("cuqml", "qpp-cpu"):
            cudaq.set_target(target)
            print(cudaq.observe(pair, cudaq.spin.z(0) + cudaq.spin.x(1), 0.4).expectation())"""
    on_cuqml, on_qpp = map(float, child(None, PLAIN).split())
    check("chk-plain-no-import", "cudaq.observe on cuqml, in a script that never imports "
          "cuqml, against the same script's on qpp-cpu", on_cuqml, on_qpp, VALUE["cuqml-fp32"],
          against="qpp-cpu, in the same child")

with cell("map", table=True):
    MAP = [  # the row; what you have; what to write instead; the bar, where both sides hold a
        # value ("equal" where they are to be the same); the id of what to watch for there
        ("observe", "[cudaq.observe(block, H, row).expectation() for row in ROWS]",
         "cuqml.observe_batch(block, H, X)", VALUE, ""),
        ("shots", "cudaq.observe(block, OBS[0], ROWS[0], shots_count=SHOTS).expectation()",
         "cuqml.observe_batch(block, OBS[0], X, shots_count=SHOTS)", None, "ref-shots-grad"),
        ("gradients",
         "cudaq.gradients.ParameterShift().compute(ROWS[0], energy, energy(ROWS[0]))",
         "torch.autograd.functional.jacobian("
         "lambda x: cuqml.observe_batch(block, H, x), X[0])", GRADIENT, "chk-two-term-off"),
        ("optimizers", "cudaq.optimizers.Adam()",
         "torch.optim.Adam([torch.nn.Parameter(X[0])])", None, ""),
        ("get-state", "[cudaq.get_state(block, row) for row in ROWS]",
         "cuqml.get_state_batch(block, X)", VALUE, "ref-tn-whole-state"),
        ("state-accessors", "[cudaq.get_state(block, row).amplitude('0111') for row in ROWS]",
         "cuqml.get_state_batch(block, X).amplitude('0111')", VALUE, ""),
        ("sample", "[list(cudaq.sample(block, row, shots_count=8)) for row in BITS]",
         "cuqml.sample_batch(block, XB, shots_count=8)", "equal", "ref-sample-grad"),
        ("sample-accessors",
         "[cudaq.sample(block, row, shots_count=8).most_probable() for row in BITS]",
         "cuqml.sample_batch(block, XB, shots_count=8).most_probable()", "equal", ""),
        ("seed", "cudaq.set_random_seed(SEED)", "cudaq.set_random_seed(SEED)", None,
         "prb-seed-before-target"),
        ("target", 'cudaq.set_target("nvidia", option="fp64")',
         'cudaq.set_target("cuqml", option="fp64")', None, "ref-layer-dtype"),
        ("target-wide", 'cudaq.set_target("tensornet")',
         'cudaq.set_target("cuqml-tensornet", option="fp64")', None, "ref-layer-dtype"),
        ("custom", 'cudaq.register_operation("hadamard", np.array([1, 1, 1, -1]) / 2 ** 0.5)',
         'cudaq.register_operation("hadamard", np.array([1, 1, 1, -1]) / 2 ** 0.5)', None,
         "ref-nonunitary"),
        ("run", "cudaq.run(flag, shots_count=4)", "cudaq.run(flag, shots_count=4)", "equal",
         "ref-tn-run"),
        ("layer", "[[cudaq.observe(block, o, row[:4] + ROWS[0][4:]).expectation()"
         " for o in OBS] for row in ROWS[:2]]",
         "cuqml.TorchLayer(block, (2, 4), OBS, init=lambda w: w.copy_(X[0, 4:].view(2, 4)))"
         ".cuda()(X[:2, :4])", VALUE, "ref-layer-dtype"),
    ]

    def selected(_):
        """What a `cudaq.set_target` left selected: the target, and its precision."""
        return f"{cudaq.get_target().name} at {cudaq.get_target().get_precision().name}"

    SHOWN = {"target": selected, "target-wide": selected}    # a row whose calls return nothing
    KEYS = {"sample": lambda out: [sorted({format(int(v), "04b") for v in row}) for row in out]}
    print("| you have, run here on `qpp-cpu` | write instead | what each returned, the second "
          "on `cuqml` | largest difference on `cuqml` | on `cuqml-tensornet` | watch for |\n"
          + "|---" * 6 + "|")
    TOOK = {}                                         # the free memory a row's own call took
    for name, have, write, held, watch in MAP:
        show, read = SHOWN.get(name, describe), KEYS.get(name, lambda result: result)
        use("qpp-cpu")
        before = torch.cuda.mem_get_info()[0]
        theirs = eval(have)
        TOOK[name] = before - torch.cuda.mem_get_info()[0]
        returned, columns = [show(theirs)], []
        for config in ("cuqml-fp32", "tn-fp32"):
            use(*CONFIGS[config])
            try:
                mine = eval(write)                    # the call alone: nothing else is a refusal
            except RuntimeError as error:
                columns.append(refused(error, watch if config == "tn-fp32"
                                       and watch.startswith("ref-tn-") else None))
                continue
            returned.append(show(mine))
            if held is None:
                columns.append("—")
            elif not isinstance(mine, (torch.Tensor, list)):
                columns.append(f"returns a {describe(mine)}")
            else:
                columns.append(check(
                    f"chk-map-{name}@{config}", f"{write} against {have}", read(mine), theirs,
                    None if held == "equal" else held[config] if held is VALUE else held))
        print(f"| `{have}` | `{write}` | {returned[0]} → {returned[1]} | {columns[0]} | "
              f"{columns[1]} | " + (f"`{watch}`" if watch else "—") + " |")

with cell("tour", table=True):
    STATES, PARITY = ["0111", "0000"], OBS[0] * OBS[1] * OBS[2] * OBS[3]
    fixed = dict(init=lambda w: w.copy_(X[0, 4:].view(2, 4)))    # every layer, row 0's weights
    LAYERS = {"layer": cuqml.TorchLayer(block, (2, 4), OBS, **fixed),
              "layer-amplitudes": cuqml.TorchLayer(block, (2, 4), amplitudes=STATES, **fixed),
              "layer-state": cuqml.TorchLayer(block, (2, 4), **fixed)}
    REFUSED = {("state", "cuqml-tensornet"): "ref-tn-whole-state",
               ("layer-state", "cuqml-tensornet"): "ref-tn-layer-state",
               ("second", "cuqml"): "ref-second-derivative"}
    use("cuqml")
    with reference("qpp-cpu"):                        # four rows; gradients on the first two
        central, shift = cudaq.gradients.CentralDifference(), cudaq.gradients.ParameterShift()
        flat = [row[:4] + ROWS[0][4:8] + [0.5] for row in ROWS[:4]]  # xs, then w, then scale
        layered = [row[:4] + ROWS[0][4:] for row in ROWS[:4]]        # xs, then the weights

        def split(v):
            return v[:4], v[4:8], v[8]

        def value(v):
            return cudaq.observe(encode, H, *split(v)).expectation()

        def weight(v):                                # the two states' probability, row 0
            state = cudaq.get_state(encode, v, *split(flat[0])[1:])
            return sum(abs(amplitude) ** 2 for amplitude in state.amplitudes(STATES))

        def total(v):
            return cudaq.observe(block, sum(OBS[1:], OBS[0]), v).expectation()

        def as_torch(slopes):                         # each row's own xs, then what rows share
            return np.concatenate([slopes[:, :4].ravel(), slopes[:, 4:].sum(0)])

        encoded = [cudaq.get_state(encode, *split(v)) for v in flat]
        states = [cudaq.get_state(block, v) for v in layered]
        slope = as_torch(np.array([central.compute(v, value, value(v)) for v in flat[:2]]))
        REF = {
            "values": [value(v) for v in flat], "adjoint": slope, "shift": slope,
            "shots": [cudaq.observe(encode, OBS[0], *split(flat[0])).expectation()] * 4,
            "state": encoded,
            "amplitudes": [state.amplitudes(STATES) for state in encoded],
            "amplitude-gradient": central.compute(flat[0][:4], weight, weight(flat[0][:4])),
            "sample": [cudaq.observe(encode, PARITY, *split(v)).expectation() for v in flat],
            "layer": [[cudaq.observe(block, o, v).expectation() for o in OBS] for v in layered],
            "layer-gradient": as_torch(np.array([shift.compute(v, total, total(v))
                                                 for v in layered[:2]])),
            "layer-amplitudes": np.array([state.amplitudes(STATES) for state in states])
            .view(float),
            "layer-state": np.array([np.array(state) for state in states]).view(float),
            "second": True,
        }

    def tour(config):
        """Every row of the tour on one configuration: its difference from CUDA-Q, or the id
        of the refusal met there."""
        target, option = CONFIGS[config]
        use(target, option)
        kind = DTYPE[option]
        xs, w, scale = X[:4, :4].to(kind), X[0, 4:8].to(kind), 0.5

        def leaf(tensor):
            return tensor.clone().requires_grad_()

        def gradient(method):
            leaves = [leaf(xs[:2]), leaf(w), torch.tensor(scale, dtype=kind, device="cuda",
                                                          requires_grad=True)]
            cuqml.observe_batch(encode, H, *leaves, diff_method=method).sum().backward()
            return torch.cat([each.grad.flatten() for each in leaves])

        def amplitude_gradient():
            inputs = leaf(xs)
            psi = cuqml.get_state_batch(encode, inputs, w, scale)
            psi.amplitudes(STATES).abs().pow(2).sum().backward()
            return inputs.grad[0]

        def layer(row):
            return LAYERS[row].to(device="cuda", dtype=kind)

        def layer_gradient():
            inputs, made = leaf(xs[:2]), layer("layer")
            made.zero_grad()
            made(inputs).sum().backward()
            return torch.cat([inputs.grad.flatten(), made.weights.grad.flatten()])

        rows = {  # the row: its label in the table, what cuqml gave for it, the bar
            "values": ("`cuqml.observe_batch(encode, H, xs, w, scale)`",
                       lambda: cuqml.observe_batch(encode, H, xs, w, scale), VALUE[config]),
            "adjoint": ("its gradient in `xs`, `w` and `scale`, by `.sum().backward()`",
                        lambda: gradient("adjoint"), GRADIENT),
            "shift": ("the same with `diff_method='parameter-shift'`",
                      lambda: gradient("parameter-shift"), GRADIENT),
            "shots": ("`cuqml.observe_batch(encode, OBS[0], xs, w, scale, shots_count=SHOTS)`, "
                      "on identical rows",
                      lambda: cuqml.observe_batch(encode, OBS[0], xs[:1].expand(4, 4), w, scale,
                                                  shots_count=SHOTS),
                      drawn(REF["shots"], SHOTS)),
            "state": ("`cuqml.get_state_batch(encode, xs, w, scale).to_numpy()`",
                      lambda: cuqml.get_state_batch(encode, xs, w, scale).to_numpy(),
                      VALUE[config]),
            "amplitudes": (f"its `.amplitudes({STATES})`",
                           lambda: cuqml.get_state_batch(encode, xs, w, scale)
                           .amplitudes(STATES), VALUE[config]),
            "amplitude-gradient": ("a gradient in `xs` through those amplitudes",
                                   amplitude_gradient, GRADIENT),
            "sample": ("`cuqml.sample_batch(encode, xs, w, scale, shots_count=SHOTS)"
                       ".expectation()`",
                       lambda: cuqml.sample_batch(encode, xs, w, scale, shots_count=SHOTS)
                       .expectation(), drawn(REF["sample"], SHOTS)),
            "layer": ("`cuqml.TorchLayer(block, (2, 4), OBS)(xs)`",
                      lambda: layer("layer")(xs), VALUE[config]),
            "layer-gradient": ("its gradient in `xs` and in the layer's weights",
                               layer_gradient, GRADIENT),
            "layer-amplitudes": (f"`cuqml.TorchLayer(block, (2, 4), amplitudes={STATES})(xs)`",
                                 lambda: layer("layer-amplitudes")(xs), VALUE[config]),
            "layer-state": ("`cuqml.TorchLayer(block, (2, 4))(xs)`",
                            lambda: layer("layer-state")(xs), VALUE[config]),
            "second": ("a second derivative of `cuqml.observe_batch(block, H, theta)` at fp64, "
                       "by `torch.autograd.gradgradcheck`",
                       lambda: torch.autograd.gradgradcheck(
                           lambda theta: cuqml.observe_batch(block, H, theta),
                           leaf(X[0].to(kind)), raise_exception=False), None),
        }
        column = {}
        for row, (call, got, limit) in rows.items():
            if row == "second" and option == "fp32":
                column[call] = "—"
                continue
            try:
                mine = got()                          # the call alone: nothing else is a refusal
            except RuntimeError as error:
                column[call] = refused(error, REFUSED.get((row, target)))
                continue
            column[call] = check(
                f"chk-tour-{row}@{config}", call, mine, REF[row], limit,
                against="torch.autograd.gradgradcheck" if row == "second" else None)
        return column

    columns = [tour(config) for config in CONFIGS]
    print("| call | " + " | ".join(f"`{target}` {option}" for target, option in CONFIGS.values())
          + " |\n" + "|---" * 5 + "|")
    for call in columns[0]:
        print(f"| {call} | " + " | ".join(column[call] for column in columns) + " |")

with cell("memory"):
    @cudaq.kernel
    def wide(theta: list[float]):                     # 40 qubits: 40 inputs, then 40 weights
        q = cudaq.qvector(40)
        for i in range(40):
            ry(theta[i], q[i])
            rz(theta[40 + i], q[i])
        for i in range(39):
            x.ctrl(q[i], q[i + 1])

    @cudaq.kernel
    def mid(theta: list[float]):                      # 20 qubits
        q = cudaq.qvector(20)
        for i in range(20):
            ry(theta[i], q[i])
        for i in range(19):
            x.ctrl(q[i], q[i + 1])

    @cudaq.kernel
    def brick(theta: list[float]):                    # 60 qubits, 60 layers deep
        q = cudaq.qvector(60)
        for depth in range(60):
            for i in range(60):
                ry(theta[i], q[i])
            for i in range(depth % 2, 59, 2):
                x.ctrl(q[i], q[i + 1])

    use("cuqml")
    XW = 2 * torch.rand(2, 80, device="cuda") - 1
    refuse("ref-memory-width", lambda: cuqml.get_state_batch(wide, XW),
           ("cuqml", "qubit count"))
    print("fewer qubits:", describe(cuqml.get_state_batch(mid, XW[:, :20])))
    use("cuqml-tensornet")                            # or the same width on the other target
    print("the other target:", describe(
        cuqml.get_state_batch(wide, XW).amplitudes(["0" * 40, "1" * 40])))
    use("cuqml")
    free, total = torch.cuda.mem_get_info()           # bytes, at this moment
    print(f"free at this moment: {free / 1e9:.1f} of {total / 1e9:.1f} GB; selecting CUDA-Q's "
          f"`tensornet` in the cell `map` took {TOOK['target-wide'] / 1e9:.1f} GB of the card")
    state = torch.complex64.itemsize * 2 ** 20        # the bytes of one 20-qubit state
    XM = torch.zeros(1 + total // state, 20, device="cuda")    # more than the whole card holds
    refuse("ref-memory-batch", lambda: cuqml.get_state_batch(mid, XM),
           ("cuqml", "reduce the batch"))
    parts = XM.split(max(1, free // 32 // state))     # a thirty-second of what is free, a part
    print(f"the {len(XM)} rows, in {len(parts)} smaller batches:", describe(torch.cat(
        [cuqml.get_state_batch(mid, part).amplitude("0" * 20).abs() ** 2 for part in parts])))
    use("cuqml-tensornet")
    refuse("ref-memory-depth", lambda: cuqml.observe_batch(brick, cudaq.spin.z(30), XW[:, :60]),
           ("cuqml", "depth"))
    print("a shallow circuit:", describe(cuqml.observe_batch(wide, cudaq.spin.z(30), XW)))

with cell("arguments"):
    @cudaq.kernel
    def sized(n: int, theta: list[float]):
        q = cudaq.qvector(n)
        for i in range(n):
            ry(theta[i], q[i])
        for i in range(n - 1):
            x.ctrl(q[i], q[i + 1])

    @cudaq.kernel
    def ceil_angle(theta: list[float]):               # a step: an angle with no derivative
        q = cudaq.qubit()
        ry(np.ceil(theta[0] / 4.0), q)

    use("cuqml")
    xs, w = X[:, :4], X[0, 4:8]                       # eight rows of data, one row of weights
    for scale in (0.5, torch.tensor(0.5, device="cuda"), torch.full((8,), 0.5, device="cuda")):
        print(f"xs (8, 4), w (4,), scale {describe(scale)}:",
              describe(cuqml.observe_batch(encode, H, xs, w, scale)))
    print("xs (4,), no batch axis:", describe(cuqml.observe_batch(encode, H, xs[0], w, 0.5)))
    shared = w.clone().requires_grad_()
    cuqml.observe_batch(encode, H, xs[:2], shared, 0.5).sum().backward()
    with reference("qpp-cpu"):
        central, weights = cudaq.gradients.CentralDifference(), ROWS[0][4:8]
        exact = [cudaq.observe(encode, H, row[:4], weights, 0.5).expectation() for row in ROWS]
        costs = [lambda v, row=row: cudaq.observe(encode, H, row[:4], v, 0.5).expectation()
                 for row in ROWS[:2]]
        summed = sum(np.array(central.compute(weights, cost, cost(weights))) for cost in costs)
        sizes = [cudaq.observe(sized, H, 4, row[:4]).expectation() for row in ROWS]
    check("chk-arguments-values", "eight rows against cudaq.observe, row by row",
          cuqml.observe_batch(encode, H, xs, w, 0.5), exact, VALUE["cuqml-fp32"])
    check("chk-arguments-shared", "the gradient of w, shared by two rows, against "
          "CentralDifference summed over them", shared.grad, summed, GRADIENT)
    check("chk-arguments-fixed", "the int n=4, one value for every row, beside eight rows "
          "against cudaq.observe, row by row", cuqml.observe_batch(sized, H, 4, xs), sizes,
          VALUE["cuqml-fp32"])
    probe("prb-one-vector", lambda: "X[:, 0], of shape (8,), is one row of eight angles and "
          "not eight rows: " + describe(cuqml.observe_batch(encode, H, X[:, 0], w, 0.5)))

    def unread():                                     # twice the columns `encode` reads
        doubled = torch.cat([xs, xs], dim=1).requires_grad_()
        cuqml.observe_batch(encode, H, doubled, w, 0.5).sum().backward()
        return ("xs with twice the columns encode reads: the largest gradient of the unread "
                f"ones is {doubled.grad[:, 4:].abs().max().item()}")

    probe("prb-unread-columns", unread)
    probe("prb-integer-in-float-slot", lambda: "a last positional 100 is scale, the kernel's "
          "float argument, and no shot count: equal to scale=100.0, " + str(torch.equal(
              cuqml.observe_batch(encode, H, xs, w, 100),
              cuqml.observe_batch(encode, H, xs, w, 100.0))))
    cudaq.set_target("qpp-cpu")
    refuse("ref-wrong-target", lambda: cuqml.observe_batch(encode, H, xs, w, 0.5), ("cuqml",))
    cudaq.set_target("cuqml")
    refuse("ref-kernel-argument-type",                # n a value per row, as a tensor
           lambda: cuqml.observe_batch(sized, H, torch.full((8,), 4, device="cuda"), xs),
           ("cuqml", "fixed"))
    refuse("ref-angle-arithmetic", lambda: cuqml.observe_batch(ceil_angle, OBS[0], xs),
           ("cuqml",))
    print("the arithmetic in torch:", describe(cuqml.observe_batch(block, H, torch.ceil(X))))
    child("prb-cpu-tensor", """
        import cuqml
        import cudaq, torch

        @cudaq.kernel
        def one(theta: list[float]):
            q = cudaq.qubit()
            ry(theta[0], q)

        cudaq.set_target("cuqml")
        print(cuqml.observe_batch(one, cudaq.spin.z(0), torch.zeros(2, 1)))""")

with cell("gradient-gates"):
    @cudaq.kernel
    def gates(theta: list[float]):
        q = cudaq.qvector(4)
        for i in range(4):
            ry(theta[i], q[i])
        rz(theta[4], q[1])
        r1(theta[5], q[2])
        u3(theta[6], theta[7], theta[8], q[3])
        y.ctrl(q[0], q[1])
        h.ctrl(q[1], q[2])
        s.ctrl(q[2], q[3])
        t.ctrl(q[3], q[0])
        x.ctrl(q[3], q[2], q[1], q[0])                # three controls, listed downwards
        swap.ctrl(q[3], q[0], q[1])
        rx(theta[9], q[0])
        ry(theta[10], q[1])
        rz(theta[11], q[2])

    @cudaq.kernel
    def crot(theta: list[float]):
        q = cudaq.qvector(4)
        for i in range(4):
            ry(theta[i], q[i])
        rx.ctrl(theta[4], q[0], q[1])
        ry.ctrl(theta[5], q[1], q[2])
        rz.ctrl(theta[6], q[2], q[3])

    def slopes(kernel, operator, rows, method="adjoint"):
        """Each row's gradient of the expectation, by cuqml on the active target."""
        leaf = rows.clone().requires_grad_()
        cuqml.observe_batch(kernel, operator, leaf, diff_method=method).sum().backward()
        return leaf.grad

    def cudaq_slopes(rule, kernel, operator, rows):
        """The same from one of CUDA-Q's own rules, on the active target."""
        def cost(theta):
            return cudaq.observe(kernel, operator, theta).expectation()
        return np.array([rule.compute(row, cost, cost(row)) for row in rows])

    BASIS = [format(k, "04b") for k in range(16)]
    states, through_gates, through_crot = [], [], []
    for target in ("cuqml", "cuqml-tensornet"):
        use(target)
        states.append(cuqml.get_state_batch(gates, X[:2]).amplitudes(BASIS))
        for method in ("adjoint", "parameter-shift"):
            through_gates.append(slopes(gates, H, X[:2], method))
            through_crot.append(slopes(crot, H, X[:2, :7], method))
    with reference("qpp-cpu"):
        shift, central = cudaq.gradients.ParameterShift(), cudaq.gradients.CentralDifference()
        exact = [cudaq.get_state(gates, row).amplitudes(BASIS) for row in ROWS[:2]]
        gates_shift = cudaq_slopes(shift, gates, H, ROWS[:2])
        crot_central = cudaq_slopes(central, crot, H, [row[:7] for row in ROWS[:2]])
        crot_shift = cudaq_slopes(shift, crot, H, [row[:7] for row in ROWS[:2]])
    FIXED = "y, h, s and t under one control, x under three listed downwards and a controlled swap"
    check("chk-state-controlled", f"the state after {FIXED}, on both targets, against "
          "cudaq.get_state", states, [exact] * 2, [VALUE["cuqml-fp32"], VALUE["tn-fp32"]])
    check("chk-grad-controlled", f"the gradient through {FIXED}, on both targets by both "
          "methods, against cudaq.gradients.ParameterShift", through_gates, [gates_shift] * 4,
          GRADIENT)
    check("chk-grad-crx", "the gradient through rx, ry and rz under a control, on both targets "
          "by both methods, against cudaq.gradients.CentralDifference", through_crot,
          [crot_central] * 4, GRADIENT)
    off = float(np.abs(crot_shift - crot_central).max())
    check("chk-two-term-off", "through rx, ry and rz under a control, cudaq.gradients."
          f"ParameterShift is {off:.1e} from CentralDifference, past the bar of {GRADIENT[0]:.0e}",
          off > GRADIENT[0], True, against="cudaq.gradients.CentralDifference on qpp-cpu")

with cell("observe-refused"):
    @cudaq.kernel
    def measured(theta: list[float]):
        q = cudaq.qvector(3)
        ry(theta[0], q[0])
        x.ctrl(q[0], q[1])
        mz(q)

    @cudaq.kernel
    def ccry(theta: list[float]):                     # ry under two controls
        q = cudaq.qvector(3)
        h(q[0])
        h(q[1])
        ry.ctrl(theta[0], q[0], q[1], q[2])

    @cudaq.kernel
    def c5ry(theta: list[float]):                     # and under five, three of them set
        q = cudaq.qvector(6)
        h(q[0])
        h(q[1])
        for i in range(2, 5):
            x(q[i])
        ry.ctrl(theta[0], q[0], q[1], q[2], q[3], q[4], q[5])

    use("cuqml")
    X1, ROWS1 = X[:, :1], [row[:1] for row in ROWS]
    ZX = OBS[2] + cudaq.spin.x(2)                     # on ccry's target; X is odd in the angle
    ZX5 = cudaq.spin.z(5) + cudaq.spin.x(5)           # the same on c5ry's
    refuse("ref-measured-observe", lambda: cuqml.observe_batch(measured, OBS[0], X1))
    with reference("qpp-cpu"):
        words = said(lambda: cudaq.observe(measured, OBS[0], ROWS1[0]))
        exact = [cudaq.observe(ccry, ZX, row).expectation() for row in ROWS1]
        exact5 = [cudaq.observe(c5ry, ZX5, row).expectation() for row in ROWS1]
    check("chk-measured-words", "the refusal is cudaq.observe's on qpp-cpu, word for word",
          said(lambda: cuqml.observe_batch(measured, OBS[0], X1)), words)
    print("sampled instead:", describe(cuqml.sample_batch(measured, X1)), "| collapsed:",
          describe(cuqml.get_state_batch(measured, X1)))
    XG = X.clone().requires_grad_()
    refuse("ref-shots-grad", lambda: cuqml.observe_batch(block, H, XG, shots_count=SHOTS),
           ("cuqml",))
    cuqml.observe_batch(block, H, XG, shots_count=0).sum().backward()
    print("with shots_count=0:", describe(XG.grad))
    check("chk-two-controls", "cuqml runs ccry batched, against cudaq.observe",
          cuqml.observe_batch(ccry, ZX, X1), exact, VALUE["cuqml-fp32"])
    refuse("ref-matrix-angle", lambda: cuqml.observe_batch(c5ry, ZX5, X1),
           ("cuqml", "cuqml-tensornet"))
    use("cuqml-tensornet")
    check("chk-matrix-angle-tn", "cuqml-tensornet runs c5ry batched",
          cuqml.observe_batch(c5ry, ZX5, X1), exact5, VALUE["tn-fp32"])

    def twice():
        theta = X[0].double().requires_grad_()
        (first,) = torch.autograd.grad(cuqml.observe_batch(block, H, theta), theta,
                                       create_graph=True)
        return torch.autograd.grad(first.sum(), theta)[0]

    use("cuqml", "fp64")
    refuse("ref-second-derivative", twice, ("cuqml",))
    use("cuqml-tensornet", "fp64")
    print("on cuqml-tensornet:", describe(twice()))
    check("chk-second-tn", "torch.autograd.gradgradcheck passes there",
          torch.autograd.gradgradcheck(lambda theta: cuqml.observe_batch(block, H, theta),
                                       X[0].double().requires_grad_(), raise_exception=False),
          True, against="torch.autograd.gradgradcheck")

with cell("state"):
    spelled, edges = [], []
    for target in ("cuqml", "cuqml-tensornet"):
        use(target)
        psi, one = cuqml.get_state_batch(block, X), cuqml.get_state_batch(block, X[0])
        print(f"on {target}: {describe(psi)}; from one row, {describe(one)}")
        if target == "cuqml":
            print(f"  to_numpy -> {describe(psi.to_numpy())}, {describe(one.to_numpy())}; "
                  f"psi[0] is a plain {type(psi[0]).__name__}")
        else:
            refuse("ref-tn-whole-state", psi.to_numpy, ("cuqml",))
        for state in (psi, one):
            print(f"  amplitude -> {describe(state.amplitude('0111'))}; amplitudes -> "
                  f"{describe(state.amplitudes(['0111', [1, 0, 0, 0]]))}")
        spelled.append([psi.amplitude("0111"), psi.amplitude([0, 1, 1, 1])])
        edges.append(cuqml.get_state_batch(block, XG).amplitude("0111").requires_grad)
    tripwire("chk-amplitude-edge", "where the arguments require grad an amplitude requires "
             "grad, on both targets", all(edges))
    with reference("qpp-cpu"):
        theirs = [cudaq.get_state(block, row) for row in ROWS]
        exact = [[state.amplitude(basis) for state in theirs] for basis in ("0111", [0, 1, 1, 1])]
    check("chk-basis-order", "amplitude('0111') and amplitude([0, 1, 1, 1]), on both targets, "
          "against cudaq.State.amplitude", spelled, [exact] * 2,
          [VALUE["cuqml-fp32"], VALUE["tn-fp32"]])
    use("cuqml")

    def bit_order():                                  # XB[0] is a row with one outcome
        key = format(int(cuqml.sample_batch(block, XB[:1], shots_count=1)[0, 0]), "04b")
        state = cuqml.get_state_batch(block, XB[:1])
        return (f"one row's outcome is the integer {int(key, 2)}, which reads as the key {key}; "
                f"|amplitude('{key}')| is {abs(complex(state.amplitude(key)[0])):.3f}, and the "
                f"state tensor's largest entry is at index {int(state[0].abs().argmax())}")

    probe("prb-bit-order", bit_order)

with cell("sample"):
    use("cuqml")
    for rows in (X, X[0]):
        out = cuqml.sample_batch(block, rows, shots_count=SHOTS)
        print(f"{describe(out)}: most_probable -> {describe(out.most_probable())}; count -> "
              f"{describe(out.count('0101'))}; expectation -> {describe(out.expectation())}; "
              f"get_marginal_counts -> {describe(out.get_marginal_counts([0, 2]))}")

    def seeded():
        cudaq.set_random_seed(SEED)
        return cuqml.sample_batch(block, X, shots_count=8)

    def seeded_early():                               # the seed, then the switch
        cudaq.set_target("qpp-cpu")
        cudaq.set_random_seed(SEED)
        cudaq.set_target("cuqml")
        return cuqml.sample_batch(block, X, shots_count=8)

    tripwire("chk-seed-repeats", "one seed, the same draws twice (cuqml against itself)",
             torch.equal(seeded(), seeded()))
    probe("prb-seed-before-target", lambda: "seeded on qpp-cpu, then switched to cuqml, twice: "
          f"the same draws, {torch.equal(seeded_early(), seeded_early())}")
    use("cuqml")
    refuse("ref-sample-grad", lambda: cuqml.sample_batch(block, XG), ("cuqml",))
    print("detached:", describe(cuqml.sample_batch(block, XG.detach())))
    with reference("qpp-cpu"):
        keys = [cudaq.sample(block, row, shots_count=8).most_probable() for row in BITS]
    check("chk-sample-key", f"format(int(v), '04b') of each row's outcome is cudaq.sample's "
          f"key for it, {keys}",
          [format(int(v), "04b") for v in cuqml.sample_batch(block, XB, shots_count=8)[:, 0]],
          keys)

with cell("layer"):
    READOUT = OBS[0] + OBS[1] + OBS[2] + OBS[3]

    def by_hand(kernel, observables, rows):
        """The layer a CUDA-Q user writes without cuqml: a call a row and a term."""
        return [[cudaq.observe(kernel, term, row).expectation() for term in observables]
                for row in rows]

    use("cuqml")
    layer = cuqml.TorchLayer(block, (2, 4), OBS)
    print("new: n_qubits", layer.n_qubits, "| weights", describe(layer.weights))
    probe("prb-layer-on-cpu", lambda: layer(X[:, :4]))     # its input on the GPU, it is not
    layer.cuda()
    for inputs in (X[:5, :4], torch.rand(3, 5, 4, device="cuda"), X[0, :4]):
        print(f"{tuple(inputs.shape)} in, {tuple(layer(inputs).shape)} out")
    print("after .cuda() and a forward: n_qubits", layer.n_qubits, "| weights",
          describe(layer.weights))
    inputs = X[:2, :4].clone().requires_grad_()
    layer(inputs).sum().backward()
    rows = [row[:4] + layer.weights.flatten().tolist() for row in ROWS]
    with reference("qpp-cpu"):
        exact = by_hand(block, OBS, rows)
        shift = cudaq_slopes(cudaq.gradients.ParameterShift(), block, READOUT, rows[:2])
    check("chk-layer-outputs", "eight rows through the layer against cudaq.observe, a call a "
          "row and a term", layer(X[:, :4]), exact, VALUE["cuqml-fp32"])
    check("chk-layer-gradient", "its gradient in two rows of inputs and in the weights against "
          "cudaq.gradients.ParameterShift",
          torch.cat([inputs.grad.flatten(), layer.weights.grad.flatten()]),
          np.concatenate([shift[:, :4].ravel(), shift[:, 4:].sum(0)]), GRADIENT)

    def filled(init):
        """Whether a layer made with that `init=` has weights that are all 3.0."""
        return bool((cuqml.TorchLayer(block, (2, 4), OBS, init=init).weights == 3.0).all())

    probe("prb-init-in-place", lambda: "init=lambda w: torch.full_like(w, 3.0) returns a "
          "tensor and writes none: the weights are 3.0, "
          + str(filled(lambda w: torch.full_like(w, 3.0))))
    tripwire("chk-init-in-place", "init=lambda w: w.fill_(3.0) writes the weights in place: "
             "they are 3.0", filled(lambda w: w.fill_(3.0)))
    refuse("ref-layer-kernel", lambda: cuqml.TorchLayer(encode, (2, 4), OBS).cuda()(X[:, :4]),
           ("cuqml",))
    print("its arguments apart:", describe(cuqml.observe_batch(encode, H, X[:, :4], X[0, 4:8],
                                                               0.5)))
    refuse("ref-layer-unread", lambda: cuqml.TorchLayer(block, (3, 4), OBS).cuda()(X[:, :4]),
           ("cuqml",))
    print("with weight_shape=(2, 4):", describe(layer(X[:, :4])))
    use("cuqml-tensornet")
    refuse("ref-tn-layer-state", lambda: cuqml.TorchLayer(block, (2, 4)).cuda()(X[:, :4]),
           ("cuqml",))
    print("with amplitudes=:", describe(cuqml.TorchLayer(
        block, (2, 4), amplitudes=["0111", "1000"]).cuda()(X[:, :4])))

with cell("program", table=True):
    # Neither real nor symmetric: its transpose, its conjugate and its adjoint are each
    # another operation.
    cudaq.register_operation("su2", np.array([0.48 + 0.36j, 0.48 + 0.64j,
                                              -0.48 + 0.64j, 0.48 - 0.36j]))

    @cudaq.kernel
    def uses_su2(theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])
        su2(q[1])
        su2.ctrl(q[0], q[1])

    THETA, OTHER = [0.7, 1.1], [0.2, 0.5]
    H2, PARITY2 = OBS[0] * OBS[1] + 0.5 * cudaq.spin.x(0), OBS[0] * OBS[1]

    def cost(theta):
        return cudaq.observe(sized, H2, 2, theta).expectation()

    def minimise():
        optimizer = cudaq.optimizers.LBFGS()
        optimizer.initial_parameters = THETA
        return optimizer.optimize(2, lambda theta: (
            cost(theta), cudaq.gradients.ParameterShift().compute(theta, cost, cost(theta))))

    PROGRAM = {  # plain CUDA-Q: no line of it names a target
        "observe": lambda: cost(THETA),
        "observe-shots": lambda: cudaq.observe(sized, PARITY2, 2, THETA,
                                               shots_count=SHOTS).expectation(),
        "gradient": lambda: cudaq.gradients.ParameterShift().compute(THETA, cost, cost(THETA)),
        "optimizer": minimise,
        "sample": lambda: cudaq.sample(sized, 2, THETA, shots_count=SHOTS).expectation(),
        "sample-explicit": lambda: cudaq.sample(
            measured, [np.pi], shots_count=4, explicit_measurements=True).get_sequential_data(),
        "amplitude": lambda: cudaq.get_state(uses_su2, THETA[:1]).amplitude("01"),
        "overlap": lambda: cudaq.get_state(uses_su2, THETA[:1]).overlap(
            cudaq.get_state(uses_su2, OTHER[:1])),
        "num-qubits": lambda: cudaq.get_state(sized, 2, THETA).num_qubits(),
        "run": lambda: cudaq.run(flag, shots_count=4),
        "custom": lambda: cudaq.observe(uses_su2, OBS[0] * cudaq.spin.y(1),
                                        THETA[:1]).expectation(),
    }
    HELD = {"observe": VALUE, "observe-shots": "drawn", "gradient": GRADIENT,
            "optimizer": VALUE, "sample": "drawn", "amplitude": VALUE, "overlap": VALUE,
            "custom": VALUE}                          # the other rows are held to equality
    NO_STATE = {"amplitude": "ref-tn-get-state", "overlap": "ref-tn-get-state",
                "num-qubits": "ref-tn-get-state", "run": "ref-tn-run"}
    use("qpp-cpu")
    theirs = {call: run() for call, run in PROGRAM.items()}
    exact = cudaq.observe(sized, PARITY2, 2, THETA).expectation()    # what the two draws estimate
    table = {call: [describe(result)] for call, result in theirs.items()}
    for config, (target, option) in CONFIGS.items():
        use(target, option)                           # the one line that changes
        mine = {}
        for call, run in PROGRAM.items():             # one seed: each draw is its own
            try:
                mine[call] = run()
            except RuntimeError as error:
                table[call].append(refused(error, NO_STATE.get(call) if "tn" in config
                                           else None))
        with reference("qpp-cpu"):                    # the energy the optimiser returned, against
            energy_there = cost(mine["optimizer"][1])    # qpp-cpu's at the parameters it returned
        for call, got in mine.items():
            ref, limit = theirs[call], HELD.get(call)
            if call == "optimizer":
                got, ref = got[0], energy_there
            if limit == "drawn":
                ref, limit = exact, drawn(exact, SHOTS)
            table[call].append(check(
                f"chk-program-{call}@{config}", f"{call} on {target} {option}", got, ref,
                limit[config] if limit is VALUE else limit))
    print("| call | on `qpp-cpu` it returned | "
          + " | ".join(f"`{target}` {option}" for target, option in CONFIGS.values()) + " |\n"
          + "|---" * 6 + "|")
    for call, cells in table.items():
        print(f"| {call} | " + " | ".join(cells) + " |")

with cell("program-refused"):
    cudaq.register_operation("lossy", np.array([1.0, 0.0, 0.0, 2.0]))    # diag(1, 2)

    @cudaq.kernel
    def uses_lossy():
        q = cudaq.qubit()
        h(q)
        lossy(q)

    use("cuqml")
    refuse("ref-state-init", lambda: cudaq.State.from_data(np.array([1, 0], dtype=np.complex64)),
           ("cuqml",))
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("ry", cudaq.BitFlipChannel(0.1))
    refuse("ref-noise", lambda: cudaq.sample(sized, 2, THETA, noise_model=noise), ("cuqml",))
    with reference("qpp-cpu"):
        norm = float(np.linalg.norm(np.array(cudaq.get_state(uses_lossy))) ** 2)
        amplitude = cudaq.get_state(sized, 2, THETA).amplitude("01")
        flags = cudaq.run(flag, shots_count=4)
    refuse("ref-nonunitary", lambda: cudaq.get_state(uses_lossy), ("cuqml",))
    print(f"qpp-cpu takes it, and returns a state of norm squared {norm:.2f}")
    use("cuqml-tensornet")
    refuse("ref-tn-get-state", lambda: cudaq.get_state(sized, 2, THETA), ("cuqml",))
    refuse("ref-tn-run", lambda: cudaq.run(flag, shots_count=4), ("cuqml",))
    use("cuqml")
    check("chk-get-state-on-cuqml", "cudaq.get_state on cuqml against qpp-cpu's",
          cudaq.get_state(sized, 2, THETA).amplitude("01"), amplitude, VALUE["cuqml-fp32"])
    check("chk-run-on-cuqml", "cudaq.run on cuqml against qpp-cpu's",
          cudaq.run(flag, shots_count=4), flags)

with cell("app-start"):
    torch.manual_seed(SEED)
    LABELS = torch.arange(64, device="cuda") % 2      # two classes of points in the plane,
    POINTS = torch.randn(64, 2, device="cuda") / 2 + (2 * LABELS[:, None] - 1)   # around -1, +1
    (TRAIN, TEST), (TRAIN_LABELS, TEST_LABELS) = POINTS.split(56), LABELS.split(56)
    T = torch.cat([TEST, TEST, X[:, 4:]], dim=1)      # a row: a point twice, then eight weights
    rows = T.double().tolist()
    use("cuqml")
    print("cudaq.observe on cuqml, one row:", cudaq.observe(block, OBS[0], rows[0]).expectation())
    values = cuqml.observe_batch(block, OBS[0], T)
    print("cuqml.observe_batch, the eight rows:", describe(values))
    both = [slopes(block, OBS[0], T[:2], method) for method in ("adjoint", "parameter-shift")]
    print("the gradient of two rows, by either diff_method:", describe(both[0]))
    with reference("qpp-cpu"):
        exact = [cudaq.observe(block, OBS[0], row).expectation() for row in rows]
        shift = cudaq_slopes(cudaq.gradients.ParameterShift(), block, OBS[0], rows[:2])
    check("chk-app-batch", "the eight rows against cudaq.observe on qpp-cpu", values, exact,
          VALUE["cuqml-fp32"])
    check("chk-app-gradient", "two rows' gradients, by both methods, against "
          "cudaq.gradients.ParameterShift", both, [shift] * 2, GRADIENT)

with cell("app-model"):
    def train(model, steps):
        """Adam on the training points' cross-entropy: each step's loss, and its seconds."""
        optimiser, losses, seconds = torch.optim.Adam(model.parameters(), lr=0.1), [], []
        for step in range(steps):
            began = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(model(TRAIN), TRAIN_LABELS)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
            seconds.append(time.perf_counter() - began)
        return losses, seconds

    def accuracy(points, labels):
        return (model(points).argmax(dim=1) == labels).float().mean().item()

    use("cuqml")
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), cuqml.TorchLayer(block, (2, 4), OBS),
                                torch.nn.Linear(4, 2)).cuda()
    print("n_qubits before the first forward:", model[1].n_qubits)
    losses, seconds = train(model, 30)
    print("n_qubits after:", model[1].n_qubits, "| the loss, every seventh step:",
          " ".join(f"{loss:.3f}" for loss in losses[::7]))
    print(f"accuracy: {accuracy(TRAIN, TRAIN_LABELS):.2f} on the {len(TRAIN)} training points, "
          f"{accuracy(TEST, TEST_LABELS):.2f} on the {len(TEST)} held out")
    print(f"one call each, not a benchmark: the first step took {seconds[0]:.3f} s, the "
          f"last {seconds[-1]:.4f} s")
    tripwire("chk-app-loss-fell", f"the loss fell, from {losses[0]:.3f} to {losses[-1]:.3f}",
             losses[-1] < losses[0])

with cell("app-check"):
    def through(points):
        """The trained layer's inputs and outputs, and the rows the circuit ran:
        [inputs..., weights...]."""
        inputs = model[0](points).detach().requires_grad_()
        weights = model[1].weights.flatten().expand(len(inputs), -1)
        return inputs, model[1](inputs), torch.cat([inputs, weights], dim=1)

    use("cuqml")
    inputs, out, T = through(TEST)
    model.zero_grad()
    out[:2].sum().backward()                          # a fixed readout of the first two rows
    rows = T.tolist()
    with reference("qpp-cpu"):
        exact = by_hand(block, OBS, rows)
        shift = cudaq_slopes(cudaq.gradients.ParameterShift(), block, READOUT, rows[:2])
    check("chk-app-outputs", "the trained layer's outputs for the held-out rows against "
          "cudaq.observe at [inputs..., weights...]", out, exact, VALUE["cuqml-fp32"])
    check("chk-app-model-gradient", "the readout's gradient in the inputs and in the weights "
          "against cudaq.gradients.ParameterShift",
          torch.cat([inputs.grad[:2].flatten(), model[1].weights.grad.flatten()]),
          np.concatenate([shift[:, :4].ravel(), shift[:, 4:].sum(0)]), GRADIENT)

with cell("app-read"):
    use("cuqml")
    psi = cuqml.get_state_batch(block, T)             # T, rows: the trained circuit's, as above
    print("the state:", describe(psi), "| each row's probabilities sum to",
          [round(p, 6) for p in psi.abs().pow(2).sum(dim=1).tolist()])
    out = cuqml.sample_batch(block, T.detach(), shots_count=SHOTS)
    likeliest = out.most_probable()
    print("most_probable:", likeliest, f"| count('{likeliest[0]}'), a row:",
          out.count(likeliest[0]).tolist())
    print("expectation:", [round(p, 3) for p in out.expectation().tolist()])
    sampled = out.get_marginal_counts([0]).expectation()
    estimated = cuqml.observe_batch(block, OBS[0], T.detach(), shots_count=SHOTS)
    with reference("qpp-cpu"):
        states = [cudaq.get_state(block, row) for row in rows]
        exact = [cudaq.observe(block, OBS[0], row).expectation() for row in rows]
    for label, values in (("get_marginal_counts([0]).expectation()", sampled.tolist()),
                          ("observe_batch(shots_count=SHOTS)", estimated.tolist()),
                          ("cudaq.observe on qpp-cpu, exactly", exact)):
        print(f"<Z0> from {label}:", [round(p, 3) for p in values])
    check("chk-app-state", "the state against cudaq.get_state", psi, states,
          VALUE["cuqml-fp32"])
    check("chk-app-shots", f"both estimates of <Z0> at {SHOTS} shots against cudaq.observe's "
          "exact value", [sampled, estimated], [exact] * 2, drawn([exact] * 2, SHOTS))

with cell("app-precision-target"):
    def twice(inputs):
        """A second derivative through the trained layer, on the active target."""
        (first,) = torch.autograd.grad(model[1](inputs).sum(), inputs, create_graph=True)
        return torch.autograd.grad(first.sum(), inputs)[0]

    cudaq.set_target("cuqml", option="fp64")
    refuse("ref-layer-dtype", lambda: model(TEST), ("cuqml",))
    model.double()
    inputs, out, T = through(TEST.double())
    with reference("qpp-cpu"):
        exact = by_hand(block, OBS, T.tolist())
    check("chk-app-fp64", "after model.double(), the layer's outputs at fp64 against "
          "cudaq.observe", out, exact, VALUE["cuqml-fp64"])
    words = said(lambda: twice(inputs))               # the state vector refuses it by name
    cudaq.set_target("cuqml-tensornet")
    model.float()                                     # nothing else changes
    inputs, out, T = through(TEST)
    with reference("qpp-cpu"):
        exact = by_hand(block, OBS, T.tolist())
    check("chk-app-tensornet", "on cuqml-tensornet, the same model's outputs against "
          "cudaq.observe", out, exact, VALUE["tn-fp32"])
    tripwire("chk-app-engine", "the same layer object refused a second derivative on cuqml, "
             f"and after the switch it gives one, {describe(twice(inputs))}",
             words is not None and "cuqml" in words)

with cell("app-wide"):
    use("cuqml-tensornet")
    OBSW = [OBS[0] * OBS[1], cudaq.spin.x(20), cudaq.spin.y(38) * cudaq.spin.x(39)]
    model = torch.nn.Sequential(torch.nn.Linear(2, 40), cuqml.TorchLayer(wide, 40, OBSW),
                                torch.nn.Linear(3, 2)).cuda()
    losses, seconds = train(model, 8)                 # the same loop, on the wide model
    print("n_qubits:", model[1].n_qubits, "| the loss, a step at a time:",
          " ".join(f"{value:.3f}" for value in losses))
    print("one call each, not a benchmark: seconds for the first, second and last step:",
          f"{seconds[0]:.3f}, {seconds[1]:.3f}, {seconds[-1]:.4f}")
    front, layer, _ = model
    inputs = front(TEST[:4]).detach()
    WIDE_OUT = layer(inputs)
    model.zero_grad()
    WIDE_OUT[0, 1].backward()                         # <X20> of the first row, in the weights
    WIDE_ROWS = torch.cat([inputs, layer.weights.expand(4, -1)], dim=1).detach()
    WIDE_SHOTS = cuqml.sample_batch(wide, WIDE_ROWS, shots_count=SHOTS)
    WIDE_STATES = WIDE_SHOTS.most_probable()          # each row's likeliest outcome, 40 bits
    WIDE_AMPLITUDES = cuqml.get_state_batch(wide, WIDE_ROWS).amplitudes(WIDE_STATES)
    print(f"each row's likeliest outcome of {SHOTS} shots, and that row's amplitude of it:")
    for outcome, amplitude in zip(WIDE_STATES, WIDE_AMPLITUDES.diagonal().tolist()):
        print(f"  {outcome}  {amplitude:.4g}")
    use("cuqml-tensornet", "fp64")
    model.double()
    WIDE_ROWS64 = torch.cat([front(TEST[:4].double()), layer.weights.expand(4, -1)], dim=1)
    WIDE_OUT64 = layer(WIDE_ROWS64[:, :40])
    print("one forward at fp64:", describe(WIDE_OUT64))

with cell("app-wide-reference"):
    gigabytes = [torch.cuda.mem_get_info()[0] / 1e9]
    rows = WIDE_ROWS.double().tolist()
    with reference("tensornet", "fp32"):
        exact = by_hand(wide, OBSW, rows)
        shift = cudaq_slopes(cudaq.gradients.ParameterShift(), wide, OBSW[1], rows[:1])[0, 40:]
        amplitudes = np.array([cudaq.get_state(wide, row).amplitudes(WIDE_STATES)
                               for row in rows])
    check("chk-wide-outputs", "the 40-qubit layer's outputs, four rows, against cudaq.observe "
          "on tensornet", WIDE_OUT, exact, VALUE["tn-fp32"])
    check("chk-wide-gradient", "the gradient of row 0's <X20> in the 40 weights against "
          "cudaq.gradients.ParameterShift on tensornet", layer.weights.grad, shift, GRADIENT)
    largest = float(np.abs(amplitudes).max())         # as check_amplitudes_wide measures them
    check("chk-wide-amplitudes", "each row's amplitudes of the four outcomes, as fractions of "
          "the largest, against cudaq.get_state(...).amplitudes on tensornet",
          WIDE_AMPLITUDES / largest, amplitudes / largest, VALUE["tn-fp32"])
    pairs = [row[0] for row in exact]
    check("chk-wide-shots", f"<Z0 Z1> from {SHOTS} shots a row, by get_marginal_counts([0, 1])"
          ".expectation(), against tensornet's exact value",
          WIDE_SHOTS.get_marginal_counts([0, 1]).expectation(), pairs, drawn(pairs, SHOTS))
    with reference("tensornet", "fp64"):
        exact64 = by_hand(wide, OBSW, WIDE_ROWS64.tolist())
    check("chk-wide-fp64", "the same forward at fp64 against tensornet at fp64", WIDE_OUT64,
          exact64, VALUE["tn-fp64"])
    gigabytes.append(torch.cuda.mem_get_info()[0] / 1e9)
    print("CUDA-Q's tensornet took these references after every cuqml call of the run; free GPU "
          "memory before it was selected at fp32 for them, and after them: "
          f"{gigabytes[0]:.1f} GB, {gigabytes[1]:.1f} GB")

with cell("neighbours", table=True):
    print("| `cudaq.set_target(...)`, no option | simulator | precision |\n|---|---|---|")
    for target in ("nvidia", "tensornet"):
        cudaq.set_target(target)
        print(f'| `"{target}"` | {cudaq.get_target().simulator} | '
              f"{cudaq.get_target().get_precision().name} |")

with cell("record", table=True):
    records = [record for entry in RUN["cells"] for record in entry["records"]]
    for id, met in _MET:                              # a refusal a table named by an id
        told = next((record for record in records if record["id"] == id), {})
        if (met["exception"], met["message"]) != (told.get("exception"), told.get("message")):
            raise LookupError(f"sample.py: a table printed `{id}` where {_shown(met)!r} was "
                              f"raised, and the record of that id holds {told!r}")
    if checked_out() != {key: RUN["stamp"][key] for key in ("commit", "dirty")}:
        raise RuntimeError("sample.py: the run is stamped with one state of the checkout, "
                           f"{RUN['stamp']['commit']} with {RUN['stamp']['dirty']} differing, "
                           f"and it ended on another: {checked_out()}")
    against = collections.Counter(record["reference"] for record in records
                                  if record["kind"] == "check")
    print("| the run | |\n|---|---|")
    print(f"| `SEED`, `SHOTS`, as the cells use them | {SEED}, {SHOTS} |")
    print(f"| `CONFIGS`, the four configurations a table's columns are | `{CONFIGS}` |")
    for kind in ("check", "refusal", "probe", "child", "tripwire"):
        print(f"| records of kind {kind} | {sum(r['kind'] == kind for r in records)} |")
    print("| the checks, by what each is against | "
          + "; ".join(f"{name}: {count}" for name, count in against.most_common()) + " |")
    print(f"| refusals a table named by an id, each the one its record holds | {len(_MET)} |")
    bars = {f'VALUE["{config}"]': held for config, held in VALUE.items()}
    for name, (limit, where) in {**bars, "GRADIENT": GRADIENT}.items():
        print(f"| the bar `{name}`, read from `{where}` | {limit:.0e} |")
    print("| the bar for a draw, by `verify/tensornet.py _within`, in its own words | "
          + ast.get_docstring(_defined("tensornet.py", "_within")) + " |")
    print("| seconds a cell, CUDA-Q's reference calls included; not a benchmark | "
          + ", ".join(f"`{entry['name']}` {entry['seconds']}" for entry in RUN["cells"][:-1])
          + " |")
    print(f"| seconds in all | {sum(entry['seconds'] for entry in RUN['cells']):.1f} |")
    print("| records not ok | " + (", ".join(f"`{id}`" for id in _failed()) or "none") + " |")

RUN["complete"] = True
_save()
sys.exit(f"sample.py: records not ok: {', '.join(_failed())}" if _failed() else 0)
