#!/usr/bin/env python3
"""Check the cuqml target against the core CUDA-Q API primitives.

Correctness is checked against CUDA-Q's own `qpp-cpu` simulator rather than against
hand-written expectations, so this stays honest if a convention changes underneath it.
`qpp-cpu` is used rather than `nvidia` because it needs no GPU memory while cuqml
holds a state vector, and correctness does not depend on which reference we pick.

    python verify/verify_api.py

Exits non-zero if any primitive is wrong or unsupported on either target.
"""

from __future__ import annotations

import json
import subprocess
import sys

import cudaq
import numpy as np

TARGETS = ["cuqml"]
REFERENCE = "qpp-cpu"
TOL = 2e-4
#: Every build of the plugin, each of which buffers a kernel's gates for itself.
BUILDS = [(target, option) for target in ("cuqml", "cuqml-tensornet")
          for option in ("fp32", "fp64")]


@cudaq.kernel
def bell_measured():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    mz(q)


@cudaq.kernel
def mixed(theta: float):
    """Exercises the gates required across both backends in one circuit."""
    q = cudaq.qvector(3)
    h(q[0])
    ry(theta, q[1])
    rz(0.4, q[2])
    r1(0.3, q[0])
    x.ctrl(q[0], q[1])
    ry.ctrl(0.5, q[1], q[2])
    swap(q[0], q[2])


# The overlap pair. These differ by a single `s`, so <phase_a|phase_b> is (1+i)/2 --
# COMPLEX. That is load-bearing: <psi|psi> is real, so a self-overlap agrees under both
# the modulus convention and the raw inner product, and a check built on one would pass
# while testing nothing. Do not "simplify" this to overlapping a state with itself.
@cudaq.kernel
def phase_a():
    q = cudaq.qvector(1)
    h(q[0])


@cudaq.kernel
def phase_b():
    q = cudaq.qvector(1)
    h(q[0])
    s(q[0])


@cudaq.kernel
def counter() -> int:
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    total = 0
    if mz(q[0]):
        total = total + 1
    if mz(q[1]):
        total = total + 1
    return total


@cudaq.kernel
def oversized():
    """2**40 amplitudes: more state vector than any GPU holds."""
    q = cudaq.qvector(40)
    h(q[0])


HAMILTONIAN = (
    0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
    + 0.3 * cudaq.spin.x(0)
    - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(2)
    + 0.7 * cudaq.spin.i(0)
)


def _report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL':<5} {name:<28} {detail}")
    return ok


def check_sample(target: str) -> bool:
    cudaq.set_target(target)
    counts = cudaq.sample(bell_measured, shots_count=4000)
    got = {k: v / 4000 for k, v in counts.items()}
    ok = set(got) <= {"00", "11"} and all(abs(v - 0.5) < 0.05 for v in got.values())
    return _report("cudaq.sample", ok, f"{ {k: round(v, 3) for k, v in got.items()} }")


def check_get_state(target: str, ref: np.ndarray) -> bool:
    cudaq.set_target(target)
    state = np.array(cudaq.get_state(mixed, 0.6), dtype=complex)
    if state.shape != ref.shape:
        return _report("cudaq.get_state", False, f"shape {state.shape} vs {ref.shape}")
    # Amplitude-for-amplitude, NOT up to global phase. Some gates are executed
    # through decompositions that drop a global phase, and the bridge restores it on
    # readout; a phase-tolerant check here would let that correction silently rot.
    worst = float(np.abs(state - ref).max())
    ok = worst < TOL
    return _report("cudaq.get_state", ok, f"max|psi-ref| = {worst:.2e} (exact, not up to phase)")


def check_observe(target: str, ref: float) -> bool:
    cudaq.set_target(target)
    got = cudaq.observe(mixed, HAMILTONIAN, 0.6).expectation()
    ok = abs(got - ref) < TOL
    return _report("cudaq.observe", ok, f"{got:.6f} vs ref {ref:.6f}")


def check_state_accessors(target: str, ref: dict) -> bool:
    """``cudaq.State``'s own accessors, against the same calls on the reference.

    Nothing in verify/ covered this surface, which is why `overlap` returned the signed
    inner product where every other backend returns its modulus -- right type, plausible
    size, wrong quantity, and no check to notice. The accessors are cheap to compare, so
    they are compared.

    `overlap` is taken SAME-TARGET on both sides rather than across them: an overlap
    needs a SimulationState, building one from an array goes through State.from_data,
    and cuqml refuses that by design. So the reference runs the same pair on qpp-cpu and
    the two scalars are compared.
    """
    cudaq.set_target(target)
    state = cudaq.get_state(mixed, 0.6)
    problems = []

    got = complex(cudaq.get_state(phase_a).overlap(cudaq.get_state(phase_b)))
    if abs(got - ref["overlap"]) > TOL:
        problems.append(f"overlap {got} vs ref {ref['overlap']}")

    arr = state.to_numpy()
    if not isinstance(arr, np.ndarray) or arr.shape != ref["state"].shape:
        problems.append(f"to_numpy shape {getattr(arr, 'shape', type(arr))}")
    elif float(np.abs(arr - ref["state"]).max()) > TOL:
        problems.append(f"to_numpy max|d| = {float(np.abs(arr - ref['state']).max()):.2e}")

    # Both spellings CUDA-Q accepts, since they must name the same amplitudes. Fixed in
    # place: the states were 000 and 101, in that order -- 101 reads the same from either
    # end, so a read from the wrong one agreed with the reference, and the two were already
    # sorted, so a sorted read did too. They are 110 and 000: 110's reverse, 011, must be
    # another amplitude of the reference state for that to tell, which is checked.
    if abs(ref["state"][0b011] - ref["state"][0b110]) < TOL:
        problems.append("110 and its reverse are one amplitude, so a reversed read passes")
    for spelling in (["110", "000"], [[1, 1, 0], [0, 0, 0]]):
        amps = np.asarray(state.amplitudes(spelling), dtype=complex)
        if float(np.abs(amps - ref["amplitudes"]).max()) > TOL:
            problems.append(f"amplitudes{spelling} = {amps} vs ref {ref['amplitudes']}")

    if state.num_qubits() != ref["num_qubits"]:
        problems.append(f"num_qubits {state.num_qubits()} vs {ref['num_qubits']}")

    return _report("cudaq.State accessors", not problems,
                   "; ".join(problems) if problems
                   else f"overlap/to_numpy/amplitudes/num_qubits agree (overlap "
                        f"{got.real:.6f})")


def check_after_failed_allocation(target: str, ref_state: np.ndarray, ref: float) -> bool:
    """A kernel too large to allocate fails by name, and the next one runs clean.

    CUDA-Q has recorded a kernel's qubits by the time its state fails to allocate, and
    nothing released them: the next kernel asked for them again on top of its own, and
    so did every kernel after it, until the process restarted. Each entry point reaches
    the allocation on its own path, so each is failed in turn and followed by a kernel
    checked against the reference.
    """
    cudaq.set_target(target)
    problems = []
    for name, call in (("get_state", lambda: cudaq.get_state(oversized)),
                       ("observe", lambda: cudaq.observe(oversized, cudaq.spin.z(0))),
                       ("sample", lambda: cudaq.sample(oversized))):
        try:
            call()
            problems.append(f"{name}: a 40-qubit state was accepted")
        except Exception as e:  # noqa: BLE001 -- the refusal itself; what follows checks it
            if "cuqml target" not in str(e):
                problems.append(f"{name}: refused without naming the target: "
                                f"{' '.join(str(e).split())[:60]}")
        try:
            state = np.array(cudaq.get_state(mixed, 0.6), dtype=complex)
            expect = cudaq.observe(mixed, HAMILTONIAN, 0.6).expectation()
        except Exception as e:  # noqa: BLE001
            problems.append(f"after {name}: {' '.join(str(e).split())[:70]}")
            continue
        if state.shape != ref_state.shape:
            problems.append(f"after {name}: {state.shape[0]} amplitudes, "
                            f"not {ref_state.shape[0]}")
            continue
        d, e = float(np.abs(state - ref_state).max()), abs(expect - ref)
        if max(d, e) > TOL:
            problems.append(f"after {name}: state {d:.1e}, <H> {e:.1e} off")
    return _report("a failed allocation, then", not problems,
                   "; ".join(problems) if problems
                   else "get_state, observe and sample each refused 40 qubits by name; "
                        "the next kernel matched the reference each time")


def _refused(kernel, *args) -> str | None:
    """What CUDA-Q says to explicit_measurements on a kernel that measures nothing, which
    it finds out by running it; None where it says nothing."""
    try:
        cudaq.sample(kernel, *args, explicit_measurements=True)
    except RuntimeError as e:
        return " ".join(str(e).split())
    return None


#: The ways CUDA-Q lets a kernel go that left its gates with the plugin: refused once it
#: has run, for measuring nothing under explicit_measurements; observed through an
#: operator that is all identity, which needs no state; and refused by the plugin itself
#: for a noise model, from inside cudaq.get_state, which skips the end of the execution.
DOORS = ("refused once run", "an identity observed", "noise refused in get_state")
IDENTITY = 0.7 * cudaq.spin.i(0)


def let_go(door: str):
    """One of ``DOORS`` on the selected target: what the call said, or returned."""
    if door == DOORS[0]:
        return _refused(mixed, 0.6)
    if door == DOORS[1]:
        return cudaq.observe(mixed, IDENTITY, 0.6).expectation()
    model = cudaq.NoiseModel()
    model.add_all_qubit_channel("h", cudaq.DepolarizationChannel(0.02))
    cudaq.set_noise(model)
    try:
        cudaq.get_state(mixed, 0.6)
    except RuntimeError as e:
        return " ".join(str(e).split())
    finally:
        cudaq.unset_noise()
    return None


def after_letting_go(target: str, option: str, door: str) -> int:
    """The process ``check_after_let_go`` starts: on a build that has run nothing yet,
    a kernel let go through ``door``, and then one CUDA-Q takes. The answer is its last
    line, whatever CUDA-Q prints before it."""
    cudaq.set_target(target, option=option)
    went = let_go(door)
    print(json.dumps({"went": went,
                      "expect": cudaq.observe(mixed, HAMILTONIAN, 0.6).expectation()}))
    return 0


def check_after_let_go(ref: float) -> bool:
    """A kernel CUDA-Q lets go without reading its state is let go whole, and the next
    runs clean.

    Each of ``DOORS`` leaves a kernel's gates with the plugin and no call that reads the
    state. A plugin that had begun no session let the qubits go and kept the gates, and
    its noise refusal kept them whatever had begun: the next kernel ran behind them --
    another state where it is as wide or wider, as here, and an error where it is
    narrower. A new process has begun no session, so each build goes through each door
    in a process of its own, and cudaq.observe after it is held to the reference.

    What the door itself has to say is the reference's where the reference says it, read
    each run: the refusal's words, the identity's value. The noise refusal is the
    plugin's own, and has to name the target.
    """
    cudaq.set_target(REFERENCE)
    said, identity = _refused(mixed, 0.6), let_go(DOORS[1])
    problems = [] if said else ["the reference took explicit_measurements with no mz"]
    for target, option in BUILDS:
        for door in DOORS:
            where = f"{target} {option}, {door}"
            done = subprocess.run([sys.executable, __file__, "--after-letting-go",
                                   target, option, door], capture_output=True, text=True)
            try:
                got = json.loads(done.stdout.strip().split("\n")[-1])
            except ValueError:
                said_instead = " ".join((done.stderr or done.stdout).split())
                problems.append(f"{where}: {said_instead[-90:]}")
                continue
            went = got["went"]
            if door == DOORS[0] and went != said:
                problems.append(f"{where}: refused as {str(went)[:50]!r}")
            if door == DOORS[1] and not abs(went - identity) <= TOL:
                problems.append(f"{where}: {went} for the reference's {identity}")
            if door == DOORS[2] and "cuqml target" not in str(went):
                problems.append(f"{where}: {str(went)[:50]!r} does not name the target")
            if not abs(got["expect"] - ref) <= TOL:
                problems.append(f"{where}: <H> {got['expect']:.6f} after it, ref {ref:.6f}")
    return _report("a kernel let go, then", not problems,
                   "; ".join(problems) if problems
                   else f"{len(BUILDS)} builds x {len(DOORS)} ways, each in a new process: "
                        f"the next kernel matched the reference")


def check_run(target: str) -> bool:
    cudaq.set_target(target)
    results = cudaq.run(counter, shots_count=200)
    ok = all(r in (0, 2) for r in results) and len(results) == 200
    spread = sorted(set(results))
    return _report("cudaq.run", ok, f"returned values {spread} over 200 shots")


def main() -> int:
    print(f"reference simulator: {REFERENCE}")
    cudaq.set_target(REFERENCE)
    ref_state = np.array(cudaq.get_state(mixed, 0.6), dtype=complex)
    ref_expect = cudaq.observe(mixed, HAMILTONIAN, 0.6).expectation()
    ref_accessors = {
        "overlap": complex(cudaq.get_state(phase_a).overlap(cudaq.get_state(phase_b))),
        "state": ref_state,
        "amplitudes": np.asarray(cudaq.get_state(mixed, 0.6).amplitudes(["110", "000"]),
                                 dtype=complex),
        "num_qubits": cudaq.get_state(mixed, 0.6).num_qubits(),
    }
    print(f"  reference <H> = {ref_expect:.6f}, state dim = {ref_state.shape[0]}\n")

    failures = 0
    for target in TARGETS:
        print(f"{target}:")
        for check in (
            lambda t=target: check_sample(t),
            lambda t=target: check_get_state(t, ref_state),
            lambda t=target: check_observe(t, ref_expect),
            lambda t=target: check_state_accessors(t, ref_accessors),
            lambda t=target: check_run(t),
            lambda t=target: check_after_failed_allocation(t, ref_state, ref_expect),
        ):
            try:
                failures += not check()
            except Exception as e:  # noqa: BLE001
                failures += 1
                _report(getattr(check, "__name__", "check"), False,
                        " ".join(str(e).split())[:150])
        print()

    print("every build:")
    try:
        failures += not check_after_let_go(ref_expect)
    except Exception as e:  # noqa: BLE001
        failures += 1
        _report("a kernel let go, then", False, " ".join(str(e).split())[:150])
    print()

    print("ALL PASS" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(after_letting_go(*sys.argv[2:]) if "--after-letting-go" in sys.argv
                     else main())
