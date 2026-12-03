# Skill Benchmark: cuqml-guide

> This is the record of the test the skill was written against. It is **not** a report of
> the skill evaluator that produces `BENCHMARK.md` in NVIDIA/cuda-quantum's `skills/`, which
> has not been run on this skill; when it is, its report replaces this file.

## What was tested

The skill was written test-first. Agents with no skill wrote a script for each task; the
skill was written from what they got wrong; fresh agents then wrote the same tasks with the
skill, and it was revised from what those got wrong. That was done four times, the last of
which found nothing to revise.

Commits d1feb61 to f928efe then changed the engine and made parts of v4 untrue:
it listed an `int` kernel argument as refused, sent a rotation under two controls to
`cuqml-tensornet`, said a captured number is not read again, and asked a kernel that computes
an angle for literal loop bounds under 50 and no captured variable. In 2026-12 the skill was
tested again on the nine tasks the series' changes bear on: first with v4 as committed,
the baseline round, then with v5, v4 edited for the series, the edited round.

- **Agents:** Claude Code subagents (`claude-fable-5-2`), a fresh one per task and round. Each
  was given the four public signatures of cuqml and the skill's text, and nothing else: it did
  not run its script, read the repository or look anything up. Its answer was one script. In
  the 2026-12 rounds each writer read its prompt from a file in one Read, where the earlier
  rounds had passed it inline, and `TorchLayer`'s signature in it shows `args`, as at f928efe;
  each then made a mkdir and the one Write of its script. The baseline round's `s8` writer
  also made one Edit of its script after the Write, reading and running nothing, and reported
  it.
- **Tasks:** the positive cases of `evals/evals.json` — twenty from the first round on, four
  added for the third (`n1` to `n4`) to probe what the skill had newly come to say. The
  2026-12 rounds ran nine: `s8`, `b02`, `b04`, `b07`, `b10`, `n1` and `n2`, which the
  untrue lines bear on; `n4`, whose ground truth named as refused what the series answers;
  and `n5`, added for `TorchLayer`'s fixed arguments.
- **Running:** every script was then run on an RTX 5090 with CUDA-Q 0.16 and the engine of the
  round: commit 726c617 for the agents with no skill, a merge under way of the fixes that
  followed it for v1, commit 4eea10b for v2, commit 8fd4077 for v3 and v4, and commit f928efe
  for the 2026-12 rounds. The edited round's scripts, run again on the engine of bb8a2d4,
  which also refuses a read outside a list, print the same lines, warnings aside.
- **Judging:** separate analyst agents read each script and its output, and verified its
  printed numbers by runs of their own against CUDA-Q's simulators — `qpp-cpu`, CUDA-Q's
  `tensornet`, `density-matrix-cpu` — not against a cuqml target. A script counts as right
  only if every number it prints is. A mistake is anything wrong, roundabout or right only
  by luck in a script, whether or not its numbers are right; it is "caused by the skill"
  where the script did what the skill said and that was the mistake. In the 2026-12 rounds
  the analysts were Claude Code subagents (`claude-opus-5-5`), one per script, each also
  given its case's ground truth and expected behaviour from `evals/evals.json`. The baseline
  round's `b07` analyst found the last clause of that case's ground truth untrue of the
  task; the clause was corrected before the edited round, and `evals/evals.json` carries the
  correction.

## Results

| agents were given | tasks | ran to the end | ran, and every printed number right | mistakes | of them caused by the skill |
|---|---:|---:|---:|---:|---:|
| no skill: the four signatures only | 20 | 10 | 10 | 43 | — |
| no skill: the signatures and the package's source | 20 | 20 | 20 | 9 | — |
| skill v1 | 20 | 20 | 20 | 10 | 2 |
| skill v2 | 20 | 20 | 20 | 2 | 0 |
| skill v3 | 24 | 24 | 24 | 2 | 0 |
| skill v4, the six tasks its edits bear on | 6 | 6 | 6 | 0 | 0 |
| skill v4 as committed, the nine tasks the series' changes bear on | 9 | 9 | 9 | 9 | 7 |
| skill v5, the same nine tasks | 9 | 9 | 9 | 1 | 0 |

Ten of the twenty scripts written from the signatures alone stopped at their first torch
optimiser: with `cudaq` imported before `cuqml`, constructing one ended the process. That
order is the first line of the skill's example. A script counts in the fourth column only
if it also ran to the end.

The first six rows predate the series: they were run on the engines named above, before it.
The last two differ from them in engine, analysts and tasks, and compare with each other.

## What the third and fourth rounds showed

- With v3, twenty-four of twenty-four scripts were right, and neither of the two mistakes
  came from the skill. v4 is v3 with four sentences changed, each of which a run showed
  true; the six tasks they bear on were written again with v4 and judged the same way.
- Three of the four changes did what they were for: a layered ansatz is written as nested
  loops again, one parameter vector is sampled as one vector, and noise after a two-qubit
  gate is one two-qubit channel, checked against `density-matrix-cpu`.
- The fourth did half. Naming `cudaq.get_state(kernel, row).amplitude(key)` as the reference
  for an amplitude removed a fallback that indexed the state by a guess. It did not make the
  two wide-circuit scripts check their amplitudes against CUDA-Q: over the four versions
  those two tasks carried such a check in one script of eight, whatever the skill said.
  Whether a script must check what its task did not ask it to check is a policy for the
  skill's owner, not a fact the skill can state.

## What the 2026-12 rounds showed

- With v4 as committed every script was right, and seven of its nine mistakes came from the
  skill, each from a line the series had made untrue: a kernel per depth, beside a comment
  that cuqml refuses an `int` (`b04`, `n5`); the user's kernel rewritten, its sweep replaced
  and its user told that a captured number is not read again (`n2`); and a rotation under two
  controls said to need `cuqml-tensornet` (`b07`).
- With v5 every script was right again, and each of those mistakes was gone, its verdict
  naming the edited line that did it: the `int` given as one plain value,
  `observe_batch(ansatz, hamiltonian, depth, theta)` and
  `TorchLayer(block, ..., args=(depth,))`; the user's kernel and sweep as written; `cuqml` for
  two controls. A comment on the example's `x.ctrl` also brought `s8` to the task's `x.ctrl`,
  where the baseline round wrote `cx` with an untrue reason, as every earlier round of that
  task had. The edited round's only mistake, `n5`'s comment that the classical layers start
  alike at every depth, is not a skill matter; the baseline round's `n5` script made it too.

## What the skill does not say

- The columns of the `(batch, 2**n)` tensor run opposite to a key: `psi[:, int(key[::-1], 2)]`
  is `psi.amplitude(key)`. No script indexed the tensor that way; `amplitude` and
  `amplitudes` are the accessors the skill names.
- The edited round's analysts found these unsaid in v5, none of them costing a script a right
  number:
  - That `cuqml` takes `rx`, `ry`, `rz`, `r1` and `u3` at an argument's angle under up to
    four controls, and how one is written: `ry.ctrl(angle, control, control, target)`, or the
    controls as a list. v5 gives only the boundary, five or more controls for
    `cuqml-tensornet`: `b07` read the rest from it, and `b02` still loaded its states with
    `ry` and `x.ctrl` alone.
  - That a kernel with no computed angle may call others: `b02` wrote its loader twice.
  - That a `float` argument takes a `(batch,)` tensor: `n4` passed a list of one instead.
  - That `cudaq.observe` too reads a captured number at every call: `n2` wrote a copy of its
    kernel for its CUDA-Q reference.
  - The overlap circuit that undoes a kernel with `cudaq.adjoint`, left out on purpose to
    keep `s3`, the task it bears on, out of this test: `b10` wrote its inverse gate by gate.

## What is in this folder

`SKILL.md` is v5, byte for byte the file the edited round's writers were given, frontmatter
and all, but for two parts rewritten since, when `import cuqml` took over the targets' build:
its *Set up* section, and the comment on `import cuqml` in *A correct script*. No round has
run those two. The three negative cases of `evals/evals.json` were not run, and its other
sixteen positive cases were last run with v3 or v4, on the engine of 8fd4077.

## Freshness

Run the tasks again when the skill, `evals/evals.json` or the engine changes: a sentence of
the skill is a claim about the engine, and was true of the commit it was run on.
