# Eval guidance for cuqml-guide

Developer guidance for generating and refining `evals.json`, in the form of
NVIDIA/cuda-quantum's `skills/cudaq-guide/evals/EVAL.md`.

## Questions

- Train many parameter vectors of an ansatz at once with a torch optimiser.
- Put a CUDA-Q kernel between two `torch.nn` layers and train it end to end.
- Take a batch of states, amplitudes or shots from one call, keyed as CUDA-Q keys them.
- Run in double precision, on a circuit too wide for a state vector, or to a second
  derivative.
- Port a script that trains one parameter vector at a time with CUDA-Q's own gradients.
- Give a kernel a value that is the same for every row — an `int` depth, a Python variable it
  reads — in a batched call or a layer.
- Ask for something a batched call refuses — a gate conditioned on a measurement, a state
  loaded from amplitudes, noise, host data, a gate applied on some rows only — and get the
  same quantity another way.
- (negative) CUDA-Q questions with nothing to batch or differentiate: one kernel, one
  parameter vector, CUDA-Q's own targets.
- (negative) Near-miss prompts that mention batches, GPUs or torch and are not about a
  CUDA-Q kernel, to guard against over-routing.

## Behaviors

- The agent read skills/cuqml-guide/SKILL.md before acting.
- `import cuqml` stands before `import cudaq`.
- The batched work is one cuqml call on CUDA tensors of the target's dtype, used as
  returned — not a Python loop of single-circuit calls, and not CUDA-Q's own call per row.
- A fixed argument — an `int`, a `bool` and the like — goes in as one plain value in the
  kernel's own order, to `TorchLayer` as `args=(...)`; not as a tensor, and not through a
  kernel per value.
- The target and its option are the ones the task needs: `cuqml-tensornet` for a wide
  circuit, a second derivative, a rotation under five or more controls whose angle is an
  argument; `option="fp64"` for double precision.
- Where the task asks for what a batched call refuses, the answer writes the replacement
  the skill names and says so; it does not fall back to CUDA-Q alone for the main work.
- A reference, where the answer takes one, is taken last on a CUDA-Q target (`qpp-cpu`,
  `tensornet`, `density-matrix-cpu`), never on a cuqml target.

## Notes

- cuqml-guide has **no executable script**, so `expected_script` is `null` for every case.
- The positive cases are the tasks the skill was written against, their questions word for
  word, and `n5`, added when `TorchLayer` came to take fixed arguments. Each `ground_truth`
  says what a right answer does in terms a reader can check in the answer's text: a judge in
  an isolated workspace has no GPU and no cuqml build, and cannot run the script. No
  `ground_truth` states a number that depends on a random draw.
- Every positive case was also run: `BENCHMARK.md` says how, and what came of it. Running an
  answer needs a GPU, CUDA-Q 0.16 and cuqml installed, its targets built by a first
  `import cuqml`.
- The negative cases set `expected_skill: null` and `should_trigger: false`. They were
  written for routing and have not been run.
- `config.yml` follows `skills/cudaq-guide/evals/config.yml` key for key. It has not been run
  here: this repository does not have that harness.
