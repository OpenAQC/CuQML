"""Timing, target selection, reporting and the shared baseline, used by every sweep.

Medians over repeated trials, with the spread reported alongside: a single shot on this
class of GPU varies enough that one number would be a claim the hardware cannot support.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time

import cuqml  # noqa: F401  -- must load before cudaq; see its module docstring
import cudaq
import torch

TRIALS = 5
WARMUP = 3

#: ``--precision`` -> the dtype a sweep's tensors take. Both targets are selected at it the
#: same way, ``cudaq.set_target(name, option=precision)``, so the comparison stays like for
#: like at either precision.
DTYPES = {"fp32": torch.float32, "fp64": torch.float64}

#: Agreement required against CUDA-Q's exact result, per precision, where both sides are
#: exact: what is left at fp32 is the state's own accumulation floor, and at fp64 the bar is
#: one no fp32 arithmetic meets, so a path that quietly narrowed prints MISMATCH.
TOL = {"fp32": 1e-4, "fp64": 1e-10}

#: One call past this many milliseconds is timed once more after the first, rather than
#: through the trials: the slowest references would otherwise take hours a cell.
ONCE_MS = 2000.0

#: Fraction of free VRAM a cell may ask for before it is skipped. An oversized cell
#: thrashes the allocator for minutes rather than raising, so it is refused up front.
_VRAM_FRACTION = 0.6


def fits_in_vram(n: int, batch: int, bytes_per_scalar: int = 4) -> bool:
    """Whether one cell's state vectors fit: the six live real/imaginary buffers a gradient
    needs -- the state, the adjoint and a checkpoint, each split into two arrays."""
    need = (1 << n) * batch * bytes_per_scalar * 6
    torch.cuda.empty_cache()      # cached-but-unused blocks are free for this purpose
    free, _ = torch.cuda.mem_get_info()
    return need < free * _VRAM_FRACTION


def timed(fn, iters: int) -> list[float]:
    """Sorted per-iteration wall times in ms, one entry per trial."""
    runs = []
    for _ in range(TRIALS):
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        runs.append((time.perf_counter() - t) / iters * 1e3)
    return sorted(runs)


def timed_gradient(value, x: torch.Tensor, iters: int) -> tuple[list[float], torch.Tensor]:
    """The trials of ``value(x).sum()``'s backward to ``x``, as ``timed`` returns them, and
    the gradient one more call leaves."""
    leaf = x.detach().clone().requires_grad_(True)

    def step():
        leaf.grad = None
        value(leaf).sum().backward()

    runs = timed(step, iters)
    step()
    return runs, leaf.grad


def timed_or_once(call, iters: int) -> tuple[float, bool]:
    """``call``'s time in ms, and whether it was timed once: past ``ONCE_MS`` a call is
    timed once more after the first, rather than through the trials."""
    torch.cuda.synchronize()
    t = time.perf_counter()
    call()
    torch.cuda.synchronize()
    if (time.perf_counter() - t) * 1e3 <= ONCE_MS:
        return median(timed(call, iters)), False
    t = time.perf_counter()
    call()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3, True


def first_call(call):
    """What ``call`` returns and its time in ms: the first call's, which a median taken
    after warm-up leaves out. ``(None, None)`` where it runs out of GPU memory."""
    torch.cuda.synchronize()
    t = time.perf_counter()
    try:
        out = call()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        return None, None
    return out, (time.perf_counter() - t) * 1e3


def cudaq_gradient(kernel, hamiltonian, angles) -> list[float]:
    """CUDA-Q's own gradient of ``<H>`` at ``angles``, by the parameter-shift rule.

    Parameter shift is the method that is *mathematically* the same object as cuqml's
    adjoint sweep: both are the exact analytic gradient, so comparing them compares two
    ways of computing one number rather than an exact result against an approximation.
    It costs ``2 * n_params`` full circuit evaluations, because ``cudaq.observe`` returns
    a plain value and the gradient has to be assembled from re-evaluations.
    """
    def cost(x) -> float:
        return cudaq.observe(kernel, hamiltonian, list(x)).expectation()

    return cudaq.gradients.ParameterShift().compute(list(angles), cost, cost(angles))


def cudaq_gradient_ms(kernel, hamiltonian, angles, batch: int, iters: int) -> float:
    """Wall time for CUDA-Q's gradient over ``batch`` parameter vectors.

    ``batch=1`` is measured outright. Above that the single-vector time is multiplied,
    because CUDA-Q has no batch axis — B parameter vectors genuinely are B independent
    gradients — and running every one at large B would dominate the sweep.
    """
    per_vector = median(timed(lambda: cudaq_gradient(kernel, hamiltonian, angles), iters))
    return per_vector * batch


def report(rows: list[dict], path: str | None) -> None:
    """Print the table, and write it beside the sweep if asked."""
    if not rows:
        return
    cols = list(rows[0])
    width = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    print("  ".join("-" * width[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(width[c]) for c in cols))
    if path:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten to {path}")


# ------------------------------------------------------------------------ figures --
#
# Flat technical-editorial styling: white canvas, near-black title, hairline grid, square
# marks. Colour names the backend and holds across every figure: NVIDIA green for
# cudaq::nvidia, blue for cudaq::cuqml.
CUQML, NVIDIA = "#0071C5", "#76B900"
INK, MUTED, HAIRLINE = "#111111", "#8a8a8a", "#e6e6e6"

#: Colour is the backend, dash is the measure: two backends, forward and gradient.
STYLES = [(CUQML, "-"), (NVIDIA, "-"), (CUQML, "--"), (NVIDIA, "--")]


def figure(path, xs, series, *, xlabel, title, subtitle, logx=False, styles=None,
           note=None):
    """Draw this run's wall times, from the values just measured rather than from the
    CSV, so the figure and the table beside it cannot disagree.

    ``series`` is ``[(label, ms), ...]``. Colour is the backend and dash is the measure,
    so a four-curve chart still reads as two backends, and the speedup is the vertical
    gap between a pair -- the table beside the figure carries the exact number.

    ``styles`` overrides that pairing for a chart with a different cast, and ``note``
    prints one muted line under the legend for a caveat the labels cannot carry.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter as FF

    plt.rcParams["font.family"] = ["Arial", "Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=13, fontweight="bold",
            color=INK)
    ax.text(0, 1.09, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)

    ax.grid(axis="y", color=HAIRLINE, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(HAIRLINE)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10, labelpad=8)
    ax.set_ylabel("wall time per call (ms)", color=MUTED, fontsize=10)

    for (label, ys), (colour, dash) in zip(series, styles or STYLES):
        ax.plot(xs, ys, color=colour, lw=2, ls=dash, marker="s", ms=5.5, mec="white",
                mew=1.2, label=label, clip_on=False)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FF(lambda v, _: f"{v:g}"))
    if logx:                      # scale first: setting it afterwards resets the ticks
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FF(lambda v, _: f"{v:.0f}"))
        ax.minorticks_off()       # else log minor ticks label sizes that were not run
    ax.set_xticks(xs)
    # A long handle: with the default the dash pattern is hidden behind the marker, and
    # dash is what separates the two measures on a four-curve chart.
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.17), ncols=2,
              fontsize=9.5, labelcolor=MUTED, handlelength=3.4, handletextpad=0.7)
    if note:
        # Below the legend, whose height is its row count -- a fixed offset would sit on
        # top of the third row on a six-curve chart.
        rows = -(-len(series) // 2)
        ax.text(0, -.19 - .085 * rows, note, transform=ax.transAxes, fontsize=8.5,
                color=MUTED, va="top")

    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {path}")


def axis(args) -> tuple[dict, str]:
    """A figure's x axis as ``figure``'s keywords, and the subtitle's note of what is held
    fixed: the width along ``--batches``, the batch along ``--ns``."""
    along_batch = args.batches is not None
    return (dict(xlabel="data samples in the batch" if along_batch else "qubits",
                 logx=along_batch),
            f", n = {args.n} qubits" if along_batch else f", batch = {args.batch} samples")


def figure_path(png: str, name: str) -> str:
    """``figures/vqa.png`` -> ``figures/vqa-qaoa.png``: one run draws a figure per
    scenario, so the stem is shared and the scenario names the file."""
    stem, _, ext = png.rpartition(".")
    return f"{stem}-{name}.{ext}" if stem else f"{png}-{name}"


def progress(text: str) -> None:
    """A line per cell while a sweep runs, so a long one is not silent.

    On stderr, so redirecting stdout still captures exactly the table.
    """
    print(text, file=sys.stderr, flush=True)


def header(title: str, against: str = "cudaq::nvidia", precision: str = "fp32",
           ours: str = "cudaq::cuqml") -> None:
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    print(f"{title}\n{name}  |  median of {TRIALS} trials, {precision}, "
          f"{ours} vs {against}\n")


def parse(description: str, **defaults) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    if "ns" in defaults:
        ap.add_argument("--ns", type=lambda s: [int(x) for x in s.split(",")],
                        default=defaults["ns"], help="qubit counts, comma-separated")
    if "n" in defaults:
        ap.add_argument("--n", type=int, default=defaults["n"], help="qubit count")
    if "batches" in defaults:
        ap.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")],
                        default=defaults["batches"], help="batch sizes, comma-separated")
    if "batch" in defaults:
        ap.add_argument("--batch", type=int, default=defaults["batch"],
                        help="data samples per gradient")
    if "reps" in defaults:
        ap.add_argument("--reps", type=int, default=defaults["reps"],
                        help="ansatz repetitions")
    if "scenarios" in defaults:
        ap.add_argument("--scenarios", type=lambda s: s.split(","),
                        default=defaults["scenarios"],
                        help="which scenarios to run, comma-separated")
    if "shots" in defaults:
        ap.add_argument("--shots", type=int, default=defaults["shots"],
                        help="time drawing this many shots per row instead")
    if "path" in defaults:
        ap.add_argument("--path", choices=["own", "ours"], default=defaults["path"],
                        help="cuTensorNet's own contraction paths, or cuqml-tensornet's")
    if "precision" in defaults:
        ap.add_argument("--precision", choices=sorted(DTYPES),
                        default=defaults["precision"],
                        help='both targets\' precision, each selected as option="..."')
    ap.add_argument("--iters", type=int, default=10, help="timed iterations per trial")
    ap.add_argument("--csv", default=None, help="also write the table here")
    ap.add_argument("--png", default=None, help="also draw this run as a figure here")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    if "precision" in defaults:
        args.dtype = DTYPES[args.precision]
    return args


def cells(args) -> list[tuple[int, int]]:
    """Every ``(n, batch)`` a sweep runs: along ``--batches`` at ``--n`` where that is
    given, else along ``--ns`` at ``--batch``. Decided by the parsed value, not by the
    command line's text, which a shortened ``--batche`` would pass unseen."""
    if args.batches is not None:
        return [(args.n, b) for b in args.batches]
    return [(n, args.batch) for n in args.ns]


def ratio(num: float, den: float, agree: bool, digits: int = 1) -> str:
    """``num / den`` as a table cell, or MISMATCH where the values behind it disagree: a
    fast wrong answer is never reported as a win."""
    return f"{num / den:.{digits}f}x" if agree else "MISMATCH"


def spread(runs: list[float]) -> str:
    return f"{runs[-1] / runs[0]:.2f}x"


def median(runs: list[float]) -> float:
    return statistics.median(runs)
